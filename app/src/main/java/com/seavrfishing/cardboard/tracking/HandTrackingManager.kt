package com.seavrfishing.cardboard.tracking

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix as AndroidMatrix
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import com.seavrfishing.cardboard.engine.Math3D
import com.seavrfishing.cardboard.engine.OneEuroFilter
import com.seavrfishing.cardboard.engine.OneEuroFilter3
import com.seavrfishing.cardboard.engine.Vec3
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.math.*

enum class TrackingTier(val labelRu: String) {
    AI_2HAND("ИИ ТРЕКИНГ 2 РУКИ"),
    AI_1HAND("ИИ ТРЕКИНГ 1 РУКА"),
    GYRO_HYBRID("ГИБРИД: ГИРО + ЖЕСТ"),
    TOUCH_DEMO("СЕНСОР + КАРБОРД")
}

/**
 * Snapshot of a single articulated hand (angles in degrees for the 5 fingers × 3 joints).
 */
data class HandPoseState(
    val detected: Boolean = false,
    val palmPos: Vec3 = Vec3(),
    val wristPitchDeg: Float = 0f,
    val wristYawDeg: Float = 0f,
    val wristRollDeg: Float = 0f,
    val pinchStrength: Float = 0f,   // 0 = open, 1 = pinched
    val fistStrength: Float = 0f,    // 0 = open, 1 = closed fist
    val fingerCurlsDeg: FloatArray = FloatArray(15), // [Thumb0..2, Index0..2, Middle0..2, Ring0..2, Pinky0..2]
    val velocity: Vec3 = Vec3(),
    val landmarks2D: FloatArray = FloatArray(42) // normalized (x,y)*21 for optional preview overlay
)

/**
 * Combined frame snapshot delivered lock-free to the OpenGL VR renderer & game engine.
 */
data class HandTrackingFrame(
    val tier: TrackingTier = TrackingTier.TOUCH_DEMO,
    val confidence: Float = 0f,
    val rightHand: HandPoseState = HandPoseState(),
    val leftHand: HandPoseState = HandPoseState(),
    val castImpulseEvent: Float = 0f,     // >0 when forward swing cast gesture fires
    val hookSetEvent: Boolean = false,    // true when sharp upward jerk triggers hook set
    val reelAngularVel: Float = 0f,       // rad/s circular cranking or pinch-reel rate
    val openPalmHoldSec: Float = 0f       // open palm hold for menu/mode switching
)

/**
 * Progressive Hand Tracking Engine:
 *   Tier 1: Rear CameraX + Google MediaPipe HandLandmarker (21 3D landmarks × 2 hands)
 *           with One-Euro velocity-adaptive smoothing.
 *   Tier 2: Single-hand AI tracking (right hand controls rod + pinch to reel/cast).
 *   Tier 3: Smooth hybrid hold + gyroscope gesture assist when hands briefly exit FOV.
 *   Tier 4: Full touch / Cardboard button fallback when camera is off or covered.
 */
class HandTrackingManager(private val context: Context) {
    private val TAG = "HandTracking"
    private val executor: ExecutorService = Executors.newSingleThreadExecutor()
    private var handLandmarker: HandLandmarker? = null
    private var cameraProvider: ProcessCameraProvider? = null
    @Volatile private var cameraActive = false
    @Volatile private var modelLoaded = false

    // Adaptive One-Euro filters for jitter-free VR hands
    private val rPosFilter = OneEuroFilter3(2.2f, 0.14f)
    private val lPosFilter = OneEuroFilter3(2.2f, 0.14f)
    private val rPitchFilter = OneEuroFilter(2.0f, 0.12f)
    private val rYawFilter = OneEuroFilter(2.0f, 0.12f)
    private val rRollFilter = OneEuroFilter(2.0f, 0.10f)
    private val lPitchFilter = OneEuroFilter(2.0f, 0.12f)
    private val lYawFilter = OneEuroFilter(2.0f, 0.12f)
    private val lRollFilter = OneEuroFilter(2.0f, 0.10f)
    private val rCurlFilters = Array(15) { OneEuroFilter(2.5f, 0.08f) }
    private val lCurlFilters = Array(15) { OneEuroFilter(2.5f, 0.08f) }

    // Previous state for gesture velocity & crank angle tracking
    private var prevRightPos = Vec3(0.18f, -0.22f, -0.45f)
    private var prevLeftAngle = 0f
    private var hasPrevLeftAngle = false
    private var lastDetectMs = 0L
    private var prevFrameMs = 0L
    private var castCooldownMs = 0L
    private var hookCooldownMs = 0L

    @Volatile
    var latestFrame: HandTrackingFrame = HandTrackingFrame()
        private set

    fun initModel() {
        executor.execute {
            try {
                // Prefer GPU delegate for real-time speed; auto-fallback to CPU if unavailable
                handLandmarker = tryCreateLandmarker(Delegate.GPU)
                    ?: tryCreateLandmarker(Delegate.CPU)
                modelLoaded = handLandmarker != null
                Log.i(TAG, "MediaPipe HandLandmarker initialized: ok=$modelLoaded")
            } catch (e: Throwable) {
                Log.w(TAG, "HandLandmarker unavailable, staying in hybrid/touch mode", e)
            }
        }
    }

    private fun tryCreateLandmarker(delegate: Delegate): HandLandmarker? {
        return try {
            val baseOpts = BaseOptions.builder()
                .setDelegate(delegate)
                .setModelAssetPath("models/hand_landmarker.task")
                .build()
            val opts = HandLandmarker.HandLandmarkerOptions.builder()
                .setBaseOptions(baseOpts)
                .setRunningMode(RunningMode.LIVE_STREAM)
                .setNumHands(2)
                .setMinHandDetectionConfidence(0.45f)
                .setMinHandPresenceConfidence(0.42f)
                .setMinTrackingConfidence(0.42f)
                .setResultListener(this::onMediaPipeResult)
                .setErrorListener { err -> Log.w(TAG, "MediaPipe error: ${err.message}") }
                .build()
            HandLandmarker.createFromOptions(context, opts)
        } catch (t: Throwable) {
            Log.w(TAG, "Delegate $delegate failed: ${t.message}")
            null
        }
    }

    fun startCamera(lifecycleOwner: LifecycleOwner) {
        if (cameraActive) return
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                cameraProvider = provider
                val analyzer = ImageAnalysis.Builder()
                    .setTargetResolution(android.util.Size(640, 480))
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .build()

                analyzer.setAnalyzer(executor) { imageProxy ->
                    processFrame(imageProxy)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    lifecycleOwner,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    analyzer
                )
                cameraActive = true
                Log.i(TAG, "CameraX rear hand tracking started")
            } catch (e: Throwable) {
                Log.w(TAG, "Failed to start CameraX rear camera", e)
                cameraActive = false
            }
        }, ContextCompat.getMainExecutor(context))
    }

    fun stopCamera() {
        cameraActive = false
        try { cameraProvider?.unbindAll() } catch (_: Throwable) {}
    }

    fun release() {
        stopCamera()
        executor.execute {
            try { handLandmarker?.close() } catch (_: Throwable) {}
            handLandmarker = null
        }
        executor.shutdown()
    }

    private fun processFrame(imageProxy: ImageProxy) {
        val lm = handLandmarker
        if (lm == null || !modelLoaded) {
            imageProxy.close()
            return
        }
        try {
            val bitmap = Bitmap.createBitmap(
                imageProxy.width, imageProxy.height, Bitmap.Config.ARGB_8888
            )
            imageProxy.planes[0].buffer.rewind()
            bitmap.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

            val rotDeg = imageProxy.imageInfo.rotationDegrees
            val inputBmp = if (rotDeg != 0) {
                val m = AndroidMatrix().apply { postRotate(rotDeg.toFloat()) }
                Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, m, true).also {
                    bitmap.recycle()
                }
            } else bitmap

            val mpImg = BitmapImageBuilder(inputBmp).build()
            lm.detectAsync(mpImg, SystemClock.uptimeMillis())
        } catch (e: Throwable) {
            Log.w(TAG, "Frame analyze error", e)
        } finally {
            imageProxy.close()
        }
    }

    private fun onMediaPipeResult(result: HandLandmarkerResult, input: com.google.mediapipe.framework.image.MPImage) {
        val now = SystemClock.uptimeMillis()
        val dt = if (prevFrameMs > 0L) ((now - prevFrameMs) / 1000f).coerceIn(0.01f, 0.2f) else 0.033f
        prevFrameMs = now

        val hands = result.landmarks()
        if (hands.isNullOrEmpty()) {
            val since = now - lastDetectMs
            val tier = if (cameraActive && modelLoaded && since < 2500L) TrackingTier.GYRO_HYBRID else TrackingTier.TOUCH_DEMO
            latestFrame = latestFrame.copy(
                tier = tier,
                confidence = if (tier == TrackingTier.GYRO_HYBRID) (1f - since / 2500f).coerceIn(0f, 1f) else 0f,
                castImpulseEvent = 0f,
                hookSetEvent = false,
                reelAngularVel = 0f
            )
            return
        }

        lastDetectMs = now
        var rState: HandPoseState? = null
        var lState: HandPoseState? = null

        val handednesses = result.handednesses()
        for (i in hands.indices) {
            val lms = hands[i]
            val wristX = lms[0].x()
            // In rear camera view, screen-right hand is right hand; fall back to handedness label
            val label = handednesses.getOrNull(i)?.firstOrNull()?.categoryName() ?: ""
            val isRight = when {
                hands.size == 2 -> wristX >= 0.48f
                label.equals("Right", ignoreCase = true) -> true
                label.equals("Left", ignoreCase = true) -> false
                else -> wristX >= 0.45f
            }

            // Convert normalized camera (x, y, z) to VR view-relative hand coords
            val rawPos = Vec3(
                (lms[9].x() - 0.5f) * 0.95f,
                (0.55f - lms[9].y()) * 0.68f - 0.14f,
                -0.44f + Math3D.clamp(-lms[9].z() * 0.9f, -0.18f, 0.18f)
            )
            val smoothPos = if (isRight) rPosFilter.filter(rawPos, dt) else lPosFilter.filter(rawPos, dt)

            // Wrist orientation from wrist(0) -> middleMCP(9) and indexMCP(5) -> pinkyMCP(17)
            val dx = lms[9].x() - lms[0].x()
            val dy = lms[0].y() - lms[9].y()
            val dz = -(lms[9].z() - lms[0].z())
            val rawPitch = Math.toDegrees(atan2(dy.toDouble(), sqrt((dx * dx + dz * dz).toDouble()))).toFloat()
            val rawYaw = Math.toDegrees(atan2(dx.toDouble(), max(0.05, dz.toDouble()))).toFloat()
            val ax = lms[17].x() - lms[5].x()
            val ay = lms[5].y() - lms[17].y()
            val rawRoll = Math.toDegrees(atan2(ay.toDouble(), ax.toDouble())).toFloat()

            val pitch = if (isRight) rPitchFilter.filter(rawPitch, dt) else lPitchFilter.filter(rawPitch, dt)
            val yaw = if (isRight) rYawFilter.filter(rawYaw, dt) else lYawFilter.filter(rawYaw, dt)
            val roll = if (isRight) rRollFilter.filter(rawRoll, dt) else lRollFilter.filter(rawRoll, dt)

            // Compute individual 3-joint curls for all 5 fingers (15 values)
            val curls = FloatArray(15)
            val chains = arrayOf(
                intArrayOf(1, 2, 3, 4),     // Thumb
                intArrayOf(5, 6, 7, 8),     // Index
                intArrayOf(9, 10, 11, 12),  // Middle
                intArrayOf(13, 14, 15, 16), // Ring
                intArrayOf(17, 18, 19, 20)  // Pinky
            )
            var fistSum = 0f
            val filters = if (isRight) rCurlFilters else lCurlFilters
            for (f in 0..4) {
                val c = chains[f]
                for (j in 0..2) {
                    val pA = lms[if (j == 0) 0 else c[j - 1]]
                    val pB = lms[c[j]]
                    val pC = lms[c[j + 1]]
                    val v1 = Vec3(pB.x() - pA.x(), pB.y() - pA.y(), pB.z() - pA.z()).normalized()
                    val v2 = Vec3(pC.x() - pB.x(), pC.y() - pB.y(), pC.z() - pB.z()).normalized()
                    val deg = Math.toDegrees(acos(Math3D.clamp(v1.dot(v2), -1f, 1f)).toDouble()).toFloat()
                    curls[f * 3 + j] = filters[f * 3 + j].filter(deg.coerceIn(0f, 105f), dt)
                    if (f > 0) fistSum += curls[f * 3 + j]
                }
            }
            val fistStrength = Math3D.clamp(fistSum / (12f * 68f), 0f, 1f)

            // Pinch strength between thumb tip(4) & index tip(8)
            val px = lms[4].x() - lms[8].x()
            val py = lms[4].y() - lms[8].y()
            val pDist = sqrt(px * px + py * py)
            val pinch = Math3D.clamp((0.11f - pDist) / 0.08f, 0f, 1f)

            val lm2d = FloatArray(42)
            for (k in 0..20) {
                lm2d[k * 2] = lms[k].x()
                lm2d[k * 2 + 1] = lms[k].y()
            }

            val vel = if (isRight) (smoothPos - prevRightPos) * (1f / dt) else Vec3()
            if (isRight) prevRightPos = smoothPos.copyVec()

            val state = HandPoseState(
                detected = true,
                palmPos = smoothPos,
                wristPitchDeg = pitch,
                wristYawDeg = yaw,
                wristRollDeg = roll,
                pinchStrength = pinch,
                fistStrength = fistStrength,
                fingerCurlsDeg = curls,
                velocity = vel,
                landmarks2D = lm2d
            )
            if (isRight && rState == null) rState = state else lState = state
        }

        val r = rState ?: latestFrame.rightHand.copy(detected = false)
        val l = lState ?: latestFrame.leftHand.copy(detected = false)

        // Progressive Gesture Detection
        var castImpulse = 0f
        var hookSet = false
        var reelAngVel = 0f

        if (r.detected) {
            // Whipping rod forward/downward launches cast
            val forwardSpeed = -r.velocity.z + (-r.velocity.y * 0.4f)
            if (forwardSpeed > 0.95f && now - castCooldownMs > 1100L) {
                castImpulse = Math3D.clamp((forwardSpeed - 0.8f) * 1.15f, 0.35f, 1.0f)
                castCooldownMs = now
            }
            // Sharp upward pull sets the hook!
            if (r.velocity.y > 0.72f && now - hookCooldownMs > 850L) {
                hookSet = true
                hookCooldownMs = now
            }
        }

        if (l.detected) {
            // Circular cranking motion around center of left-hand workspace reels line!
            val cx = l.palmPos.x + 0.14f
            val cy = l.palmPos.y + 0.18f
            val rad = sqrt(cx * cx + cy * cy)
            if (rad > 0.035f) {
                val ang = atan2(cy, cx)
                if (hasPrevLeftAngle) {
                    var delta = ang - prevLeftAngle
                    while (delta > PI) delta -= (2 * PI).toFloat()
                    while (delta < -PI) delta += (2 * PI).toFloat()
                    reelAngVel = Math3D.clamp(abs(delta) / dt, 0f, 18f)
                }
                prevLeftAngle = ang
                hasPrevLeftAngle = true
            }
            // Also pinching left hand smoothly reels in (accessibility!)
            if (l.pinchStrength > 0.65f) {
                reelAngVel = max(reelAngVel, 6.5f)
            }
        } else if (r.detected && r.pinchStrength > 0.72f) {
            // Progressive 1-hand fallback: pinching right hand reels!
            reelAngVel = 6.0f
        } else {
            hasPrevLeftAngle = false
        }

        val tier = when {
            r.detected && l.detected -> TrackingTier.AI_2HAND
            r.detected || l.detected -> TrackingTier.AI_1HAND
            else -> TrackingTier.GYRO_HYBRID
        }

        latestFrame = HandTrackingFrame(
            tier = tier,
            confidence = 1f,
            rightHand = r,
            leftHand = l,
            castImpulseEvent = castImpulse,
            hookSetEvent = hookSet,
            reelAngularVel = reelAngVel
        )
    }
}
