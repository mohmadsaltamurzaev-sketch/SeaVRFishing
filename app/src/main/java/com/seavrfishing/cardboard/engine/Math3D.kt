package com.seavrfishing.cardboard.engine

import kotlin.math.*

data class Vec3(var x: Float = 0f, var y: Float = 0f, var z: Float = 0f) {
    operator fun plus(o: Vec3) = Vec3(x + o.x, y + o.y, z + o.z)
    operator fun minus(o: Vec3) = Vec3(x - o.x, y - o.y, z - o.z)
    operator fun times(s: Float) = Vec3(x * s, y * s, z * s)
    fun length(): Float = sqrt(x * x + y * y + z * z)
    fun lengthSq(): Float = x * x + y * y + z * z
    fun normalized(): Vec3 {
        val l = length()
        return if (l > 1e-6f) Vec3(x / l, y / l, z / l) else Vec3(0f, 1f, 0f)
    }
    fun cross(o: Vec3) = Vec3(
        y * o.z - z * o.y,
        z * o.x - x * o.z,
        x * o.y - y * o.x
    )
    fun dot(o: Vec3) = x * o.x + y * o.y + z * o.z
    fun copyVec() = Vec3(x, y, z)
    fun set(nx: Float, ny: Float, nz: Float) { x = nx; y = ny; z = nz }
    fun lerp(target: Vec3, t: Float) = Vec3(
        x + (target.x - x) * t,
        y + (target.y - y) * t,
        z + (target.z - z) * t
    )
}

object Math3D {
    fun clamp(v: Float, lo: Float, hi: Float): Float = max(lo, min(hi, v))
    fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t
    fun smoothstep(e0: Float, e1: Float, x: Float): Float {
        val t = clamp((x - e0) / (e1 - e0), 0f, 1f)
        return t * t * (3f - 2f * t)
    }

    /** Compute wave surface height matching OceanShader's exact Gerstner approximation. */
    fun oceanHeight(x: Float, z: Float, time: Float): Float {
        var h = 0f
        h += sin(x * 0.19f + z * 0.11f + time * 1.15f) * 0.16f
        h += sin(x * -0.14f + z * 0.27f + time * 1.48f) * 0.11f
        h += sin(x * 0.37f - z * 0.21f + time * 2.05f) * 0.055f
        h += sin(x * -0.07f - z * 0.09f + time * 0.72f) * 0.22f
        h += cos(x * 0.58f + z * 0.43f + time * 2.65f) * 0.028f
        return h - 0.85f // sea level baseline below pier deck (y = 0)
    }

    fun quatToMatrix(qx: Float, qy: Float, qz: Float, qw: Float, out: FloatArray) {
        val xx = qx * qx; val yy = qy * qy; val zz = qz * qz
        val xy = qx * qy; val xz = qx * qz; val yz = qy * qz
        val wx = qw * qx; val wy = qw * qy; val wz = qw * qz

        out[0] = 1f - 2f * (yy + zz)
        out[1] = 2f * (xy + wz)
        out[2] = 2f * (xz - wy)
        out[3] = 0f

        out[4] = 2f * (xy - wz)
        out[5] = 1f - 2f * (xx + zz)
        out[6] = 2f * (yz + wx)
        out[7] = 0f

        out[8] = 2f * (xz + wy)
        out[9] = 2f * (yz - wx)
        out[10] = 1f - 2f * (xx + yy)
        out[11] = 0f

        out[12] = 0f; out[13] = 0f; out[14] = 0f; out[15] = 1f
    }
}

/**
 * Velocity-adaptive One-Euro filter for rock-steady yet low-latency hand tracking.
 */
class OneEuroFilter(
    private val minCutoff: Float = 1.6f,
    private val beta: Float = 0.06f,
    private val dCutoff: Float = 1.0f
) {
    private var hasPrev = false
    private var prevRaw = 0f
    private var prevFiltered = 0f
    private var prevDeriv = 0f

    private fun alpha(cutoff: Float, dt: Float): Float {
        val tau = 1.0f / (2.0f * PI.toFloat() * cutoff)
        return 1.0f / (1.0f + tau / max(dt, 1e-4f))
    }

    fun filter(value: Float, dt: Float): Float {
        if (!hasPrev) {
            hasPrev = true
            prevRaw = value
            prevFiltered = value
            prevDeriv = 0f
            return value
        }
        val safeDt = Math3D.clamp(dt, 1e-3f, 0.2f)
        val rawDeriv = (value - prevRaw) / safeDt
        val aD = alpha(dCutoff, safeDt)
        val deriv = aD * rawDeriv + (1f - aD) * prevDeriv
        val cutoff = minCutoff + beta * abs(deriv)
        val a = alpha(cutoff, safeDt)
        val filtered = a * value + (1f - a) * prevFiltered
        prevRaw = value
        prevFiltered = filtered
        prevDeriv = deriv
        return filtered
    }

    fun reset() { hasPrev = false }
}

class OneEuroFilter3(
    minCutoff: Float = 1.8f,
    beta: Float = 0.08f
) {
    private val fx = OneEuroFilter(minCutoff, beta)
    private val fy = OneEuroFilter(minCutoff, beta)
    private val fz = OneEuroFilter(minCutoff, beta)

    fun filter(v: Vec3, dt: Float): Vec3 = Vec3(
        fx.filter(v.x, dt),
        fy.filter(v.y, dt),
        fz.filter(v.z, dt)
    )

    fun reset() {
        fx.reset(); fy.reset(); fz.reset()
    }
}
