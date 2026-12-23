package com.seavrfishing.cardboard.vr

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.opengl.Matrix
import android.view.Surface
import android.view.WindowManager
import com.seavrfishing.cardboard.engine.Math3D
import kotlin.math.*

/**
 * Low-latency Cardboard head orientation tracker using sensor fusion
 * (TYPE_GAME_ROTATION_VECTOR -> TYPE_ROTATION_VECTOR fallback).
 * Supports smooth yaw recentering and touch-drag look when testing without goggles.
 */
class HeadTracker(private val context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as SensorManager
    private val rotSensor: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
            ?: sensorManager.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

    private val rawRotMat = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
    private val remappedMat = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
    private val tmpMat = FloatArray(16)
    private val lock = Any()

    @Volatile var hasSensor = false
    private var hasAutoCentered = false
    private var yawOffsetRad = 0f
    private var touchYawRad = 0f
    private var touchPitchRad = -0.10f // gently looking out over the sea!
    private var currentYaw = 0f
    private var currentPitch = -0.10f
    private var currentRoll = 0f

    // Head angular velocity proxy for hybrid gesture assist
    var pitchVelocity = 0f
        private set
    private var lastPitch = 0f
    private var lastNs = 0L

    fun start() {
        rotSensor?.let {
            sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME)
            hasSensor = true
        }
    }

    fun stop() {
        sensorManager.unregisterListener(this)
    }

    fun recenter() {
        synchronized(lock) {
            yawOffsetRad = currentYaw
            touchYawRad = 0f
            touchPitchRad = -0.10f
        }
    }

    fun addTouchDelta(dxRad: Float, dyRad: Float) {
        synchronized(lock) {
            touchYawRad += dxRad
            touchPitchRad = Math3D.clamp(touchPitchRad + dyRad, -1.15f, 1.05f)
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    override fun onSensorChanged(event: SensorEvent) {
        if (event.sensor.type != Sensor.TYPE_GAME_ROTATION_VECTOR &&
            event.sensor.type != Sensor.TYPE_ROTATION_VECTOR
        ) return

        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        @Suppress("DEPRECATION")
        val rot = wm.defaultDisplay?.rotation ?: Surface.ROTATION_90

        synchronized(lock) {
            SensorManager.getRotationMatrixFromVector(rawRotMat, event.values)
            when (rot) {
                // Upright Cardboard goggles looking out through rear camera (-Z_dev -> horizon!)
                Surface.ROTATION_90 -> SensorManager.remapCoordinateSystem(
                    rawRotMat, SensorManager.AXIS_MINUS_Y, SensorManager.AXIS_MINUS_Z, remappedMat
                )
                Surface.ROTATION_270 -> SensorManager.remapCoordinateSystem(
                    rawRotMat, SensorManager.AXIS_Y, SensorManager.AXIS_MINUS_Z, remappedMat
                )
                else -> SensorManager.remapCoordinateSystem(
                    rawRotMat, SensorManager.AXIS_X, SensorManager.AXIS_MINUS_Z, remappedMat
                )
            }
            val orientation = FloatArray(3)
            SensorManager.getOrientation(remappedMat, orientation)
            val rawYaw = -orientation[0]
            val rawPitch = -orientation[1]
            val rawRoll = -orientation[2]

            if (!hasAutoCentered) {
                yawOffsetRad = rawYaw
                hasAutoCentered = true
            }

            val now = event.timestamp
            if (lastNs > 0L) {
                val dt = ((now - lastNs) / 1e9f).coerceIn(0.004f, 0.2f)
                pitchVelocity = (rawPitch - lastPitch) / dt
            }
            lastPitch = rawPitch
            lastNs = now
            currentYaw = rawYaw
            currentPitch = rawPitch
            currentRoll = rawRoll
        }
    }

    /**
     * Fill a camera view orientation rotation matrix (inverse head rotation)
     * plus return yaw/pitch so hands & gaze reticle orient cleanly in world space.
     */
    fun getViewAngles(): FloatArray {
        synchronized(lock) {
            return if (hasSensor) {
                floatArrayOf(
                    (currentYaw - yawOffsetRad) + touchYawRad,
                    Math3D.clamp(currentPitch, -1.2f, 1.2f),
                    Math3D.clamp(currentRoll, -0.8f, 0.8f)
                )
            } else {
                floatArrayOf(touchYawRad, touchPitchRad, 0f)
            }
        }
    }

    fun buildViewMatrix(eyePosX: Float, eyePosY: Float, eyePosZ: Float, outView: FloatArray) {
        val angles = getViewAngles()
        val yawDeg = Math.toDegrees(angles[0].toDouble()).toFloat()
        val pitchDeg = Math.toDegrees(angles[1].toDouble()).toFloat()
        val rollDeg = Math.toDegrees(angles[2].toDouble()).toFloat()

        Matrix.setIdentityM(outView, 0)
        Matrix.rotateM(outView, 0, -rollDeg, 0f, 0f, 1f)
        Matrix.rotateM(outView, 0, -pitchDeg, 1f, 0f, 0f)
        Matrix.rotateM(outView, 0, -yawDeg, 0f, 1f, 0f)
        Matrix.translateM(outView, 0, -eyePosX, -eyePosY, -eyePosZ)
    }

    fun getForwardDir(): FloatArray {
        val a = getViewAngles()
        val yaw = a[0]
        val pitch = a[1]
        val cosP = cos(pitch)
        return floatArrayOf(
            -sin(yaw) * cosP,
            sin(pitch),
            -cos(yaw) * cosP
        )
    }
}
