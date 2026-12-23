package com.seavrfishing.cardboard

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.TypedValue
import android.view.Gravity
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowInsets
import android.view.WindowInsetsController
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.seavrfishing.cardboard.audio.SoundEngine
import com.seavrfishing.cardboard.game.FishingGame
import com.seavrfishing.cardboard.game.FishingPhase
import com.seavrfishing.cardboard.tracking.HandTrackingManager
import com.seavrfishing.cardboard.vr.HeadTracker
import com.seavrfishing.cardboard.vr.SeaVRRenderer
import kotlin.math.abs

/**
 * Fullscreen landscape VR Activity for SeaVR Fishing (Cardboard + Progressive Hand Tracking).
 * Controls work effortlessly both inside Cardboard goggles (rear camera AI hand tracking,
 * head tracking, magnetic/screen tap trigger, volume button reel) and in handheld Mono mode!
 */
class MainActivity : AppCompatActivity() {

    private lateinit var glView: GLSurfaceView
    private lateinit var soundEngine: SoundEngine
    private lateinit var headTracker: HeadTracker
    private lateinit var handTracking: HandTrackingManager
    private lateinit var game: FishingGame
    private lateinit var renderer: SeaVRRenderer

    private var lastTouchX = 0f
    private var lastTouchY = 0f
    private var touchDownMs = 0L
    private var isDragging = false

    private lateinit var modeBtn: Button
    private lateinit var controlsBar: LinearLayout

    private val cameraPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                handTracking.startCamera(this)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        soundEngine = SoundEngine()
        headTracker = HeadTracker(this)
        handTracking = HandTrackingManager(this)
        handTracking.initModel()

        game = FishingGame(soundEngine)
        game.onHapticPulse = { ms, amp -> triggerVibration(ms, amp) }

        renderer = SeaVRRenderer(this, headTracker, handTracking, game)

        // Root frame with GL surface + minimal auto-clean controls bar
        val root = FrameLayout(this)

        glView = GLSurfaceView(this).apply {
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 24, 0)
            preserveEGLContextOnPause = true
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        root.addView(
            glView,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )

        controlsBar = buildOverlayBar()
        root.addView(
            controlsBar,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT,
                FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            ).apply {
                bottomMargin = dp(12)
            }
        )

        setContentView(root)
        enterImmersiveMode()
        setupTouchHandling()

        // Request rear camera permission for real MediaPipe AI Hand Tracking!
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            handTracking.startCamera(this)
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    private fun buildOverlayBar(): LinearLayout {
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(8), dp(6), dp(8), dp(6))
            background = GradientDrawable().apply {
                setColor(Color.argb(140, 8, 22, 34))
                cornerRadius = dp(24).toFloat()
                setStroke(dp(1), Color.argb(120, 94, 231, 223))
            }
        }

        fun makeBtn(text: String, onClick: () -> Unit): Button = Button(this).apply {
            this.text = text
            isAllCaps = false
            setTextColor(Color.WHITE)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f)
            setPadding(dp(12), dp(4), dp(12), dp(4))
            minHeight = dp(32)
            minWidth = 0
            background = GradientDrawable().apply {
                setColor(Color.argb(180, 18, 58, 78))
                cornerRadius = dp(16).toFloat()
            }
            setOnClickListener { onClick() }
        }

        val sp = { dp(6) }
        modeBtn = makeBtn("VR Карборд") {
            renderer.cardboardStereo = !renderer.cardboardStereo
            modeBtn.text = if (renderer.cardboardStereo) "VR Карборд" else "Моно 3D"
            // Slightly dim controls in goggles mode so they don't distract
            controlsBar.alpha = if (renderer.cardboardStereo) 0.35f else 0.92f
        }
        val recenterBtn = makeBtn("Центр") { headTracker.recenter() }
        val skyBtn = makeBtn("Закат/День") { game.cycleTimeOfDay() }
        val castBtn = makeBtn("Заброс / Подсечка") {
            game.triggerCastOrAction(0.84f, headTracker.getForwardDir())
        }

        bar.addView(modeBtn)
        bar.addView(View(this), LinearLayout.LayoutParams(sp(), 1))
        bar.addView(recenterBtn)
        bar.addView(View(this), LinearLayout.LayoutParams(sp(), 1))
        bar.addView(skyBtn)
        bar.addView(View(this), LinearLayout.LayoutParams(sp(), 1))
        bar.addView(castBtn)
        bar.alpha = 0.35f
        return bar
    }

    private fun setupTouchHandling() {
        glView.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    lastTouchX = ev.x
                    lastTouchY = ev.y
                    touchDownMs = System.currentTimeMillis()
                    isDragging = false
                    game.touchActionHeld = true
                    if (game.phase == FishingPhase.BITE || game.phase == FishingPhase.NIBBLE ||
                        game.phase == FishingPhase.CAUGHT || game.phase == FishingPhase.SNAPPED
                    ) {
                        game.pendingHookOrDismiss = true
                    }
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = ev.x - lastTouchX
                    val dy = ev.y - lastTouchY
                    if (abs(dx) > 4f || abs(dy) > 4f) isDragging = true
                    lastTouchX = ev.x
                    lastTouchY = ev.y
                    // Smooth drag-look fallback when testing without Cardboard goggles!
                    if (game.phase != FishingPhase.CAST_CHARGE) {
                        headTracker.addTouchDelta(-dx * 0.0045f, -dy * 0.0038f)
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    game.touchActionHeld = false
                    if (game.phase == FishingPhase.CAST_CHARGE) {
                        game.pendingCastRelease = true
                    }
                    true
                }
                else -> false
            }
        }
    }

    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        // Volume buttons act as convenient Cardboard side-triggers for reeling & casting!
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            if (game.phase == FishingPhase.READY) {
                game.triggerCastOrAction(0.86f, headTracker.getForwardDir())
            } else if (game.phase == FishingPhase.BITE || game.phase == FishingPhase.NIBBLE ||
                game.phase == FishingPhase.CAUGHT || game.phase == FishingPhase.SNAPPED
            ) {
                game.pendingHookOrDismiss = true
            } else {
                game.touchActionHeld = true
            }
            return true
        }
        return super.onKeyDown(keyCode, event)
    }

    override fun onKeyUp(keyCode: Int, event: KeyEvent?): Boolean {
        if (keyCode == KeyEvent.KEYCODE_VOLUME_UP || keyCode == KeyEvent.KEYCODE_VOLUME_DOWN) {
            game.touchActionHeld = false
            return true
        }
        return super.onKeyUp(keyCode, event)
    }

    private fun triggerVibration(ms: Long, amp: Int) {
        try {
            val vib = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                vm.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            }
            vib.vibrate(VibrationEffect.createOneShot(ms, amp.coerceIn(1, 255)))
        } catch (_: Throwable) {}
    }

    private fun enterImmersiveMode() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            window.insetsController?.let {
                it.hide(WindowInsets.Type.statusBars() or WindowInsets.Type.navigationBars())
                it.systemBarsBehavior = WindowInsetsController.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            }
        } else {
            @Suppress("DEPRECATION")
            window.decorView.systemUiVisibility = (
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    or View.SYSTEM_UI_FLAG_FULLSCREEN
                    or View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                    or View.SYSTEM_UI_FLAG_LAYOUT_STABLE
                    or View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                    or View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                )
        }
    }

    private fun dp(v: Int): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v.toFloat(), resources.displayMetrics).toInt()

    override fun onResume() {
        super.onResume()
        enterImmersiveMode()
        glView.onResume()
        headTracker.start()
        soundEngine.start()
    }

    override fun onPause() {
        soundEngine.stop()
        headTracker.stop()
        glView.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        handTracking.release()
        super.onDestroy()
    }
}
