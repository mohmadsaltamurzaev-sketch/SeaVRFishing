package com.seavrfishing.cardboard.audio

import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import java.util.Random
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.*

/**
 * Procedural stereo PCM AudioTrack synthesizer for SeaVR Fishing.
 * Zero external MP3 dependencies — generates ambient surf, breeze, distant gulls,
 * rod cast whoosh, water splashes, spinning reel clicks, line tension hum, and catch chime.
 */
class SoundEngine {
    private val sampleRate = 22050
    private val running = AtomicBoolean(false)
    private var thread: Thread? = null
    private val rng = Random(1337)

    // Trigger queues (thread-safe volatile fields for lock-free audio mixing)
    @Volatile private var whooshEnv = 0f
    @Volatile private var whooshPitch = 1f
    @Volatile private var splashEnv = 0f
    @Volatile private var splashScale = 1f
    @Volatile private var biteEnv = 0f
    @Volatile private var clickPulse = 0f
    @Volatile private var lineTension = 0f
    @Volatile private var fishPulling = 0f
    @Volatile private var catchChimeTime = -1f
    @Volatile private var snapEnv = 0f
    @Volatile private var gullTime = -1f
    @Volatile private var gullCooldown = 7f

    fun start() {
        if (running.getAndSet(true)) return
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_STEREO,
            AudioFormat.ENCODING_PCM_16BIT
        ).coerceAtLeast(2048)

        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_GAME)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build()
            )
            .setBufferSizeInBytes(minBuf * 2)
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()

        thread = Thread({
            val frames = 512
            val pcm = ShortArray(frames * 2)
            var t = 0.0
            val dt = 1.0 / sampleRate
            var lpSurfL = 0f
            var lpSurfR = 0f
            var lpWhoosh = 0f
            var lpSplash = 0f
            var bpGull = 0f
            var clickPhase = 0f

            try {
                track.play()
                while (running.get()) {
                    gullCooldown -= frames.toFloat() / sampleRate
                    if (gullCooldown <= 0f && gullTime < 0f) {
                        gullTime = 0f
                        gullCooldown = 9f + rng.nextFloat() * 14f
                    }

                    for (i in 0 until frames) {
                        val tf = t.toFloat()
                        val wL = (rng.nextFloat() * 2f - 1f)
                        val wR = (rng.nextFloat() * 2f - 1f)

                        // Gentle coastal ocean surf swell (stereo phase shifted)
                        val surfLfoL = 0.24f + 0.19f * (0.5f + 0.5f * sin(tf * 0.42f))
                        val surfLfoR = 0.24f + 0.19f * (0.5f + 0.5f * sin(tf * 0.42f + 1.1f))
                        lpSurfL += (wL - lpSurfL) * 0.045f
                        lpSurfR += (wR - lpSurfR) * 0.045f
                        var outL = lpSurfL * surfLfoL * 0.36f
                        var outR = lpSurfR * surfLfoR * 0.36f

                        // Soft high-altitude sea breeze
                        outL += (wL - lpSurfL) * 0.015f
                        outR += (wR - lpSurfR) * 0.015f

                        // Distant seagull cry
                        val gt = gullTime
                        if (gt >= 0f) {
                            if (gt < 0.72f) {
                                val env = sin(gt / 0.72f * PI.toFloat()).pow(1.4f)
                                val freq = 2250f - gt * 980f + sin(gt * 28f) * 65f
                                bpGull += 2f * PI.toFloat() * freq * dt.toFloat()
                                val s = sin(bpGull) * env * 0.032f
                                outL += s * 0.35f
                                outR += s * 0.85f
                                gullTime = gt + dt.toFloat()
                            } else {
                                gullTime = -1f
                            }
                        }

                        // Rod cast whoosh
                        val we = whooshEnv
                        if (we > 0.002f) {
                            val alpha = (0.04f + 0.28f * we) * whooshPitch
                            lpWhoosh += (wL - lpWhoosh) * alpha.coerceIn(0.02f, 0.85f)
                            val s = (wL - lpWhoosh * 0.6f) * we * 0.42f
                            outL += s * 0.7f
                            outR += s * 1.0f
                            whooshEnv = we * 0.99935f
                        }

                        // Bobber / fish splash
                        val se = splashEnv
                        if (se > 0.002f) {
                            lpSplash += (wR - lpSplash) * (0.14f + 0.32f * se)
                            val drop = sin(tf * 320f * (1.2f - se * 0.4f)) * se * se * 0.14f
                            val s = (lpSplash * se * 0.65f + drop) * splashScale
                            outL += s
                            outR += s * 0.96f
                            splashEnv = se * 0.99955f
                        }

                        // Bite alert splash + chime ping
                        val be = biteEnv
                        if (be > 0.002f) {
                            val ping = sin(tf * 2f * PI.toFloat() * 780f) * be * 0.16f
                            outL += ping; outR += ping
                            biteEnv = be * 0.9992f
                        }

                        // Crisp mechanical spinning reel ratchet click
                        val cp = clickPulse
                        if (cp > 0.01f) {
                            clickPhase += 0.35f
                            val tick = sin(clickPhase * 22f) * cp * 0.25f
                            outL += tick * 0.85f
                            outR += tick * 0.65f
                            clickPulse = cp * 0.985f
                        }

                        // Line tension hum + drag scream
                        val tens = lineTension
                        if (tens > 0.32f) {
                            val humFreq = 160f + tens * 420f
                            val hum = sin(tf * 2f * PI.toFloat() * humFreq) * (tens - 0.32f) * 0.10f
                            val drag = if (fishPulling > 0.25f) {
                                sin(tf * 2f * PI.toFloat() * (14f + tens * 22f)).sign * fishPulling * 0.06f
                            } else 0f
                            outL += hum + drag
                            outR += hum + drag
                        }

                        // Line snap twang
                        val sn = snapEnv
                        if (sn > 0.002f) {
                            val tw = sin(tf * 2f * PI.toFloat() * (420f - (1f - sn) * 320f)) * sn * 0.35f
                            outL += tw; outR += tw
                            snapEnv = sn * 0.9991f
                        }

                        // Triumphant catch chord fanfare (C5 -> E5 -> G5 -> C6)
                        val ct = catchChimeTime
                        if (ct >= 0f) {
                            if (ct < 1.8f) {
                                val freqs = floatArrayOf(523.25f, 659.25f, 783.99f, 1046.5f)
                                var chime = 0f
                                for (idx in freqs.indices) {
                                    val start = idx * 0.11f
                                    if (ct > start) {
                                        val lt = ct - start
                                        chime += sin(lt * 2f * PI.toFloat() * freqs[idx]) * exp(-lt * 2.6f) * 0.12f
                                    }
                                }
                                outL += chime; outR += chime
                                catchChimeTime = ct + dt.toFloat()
                            } else {
                                catchChimeTime = -1f
                            }
                        }

                        pcm[i * 2] = (outL.coerceIn(-0.95f, 0.95f) * 32767f).toInt().toShort()
                        pcm[i * 2 + 1] = (outR.coerceIn(-0.95f, 0.95f) * 32767f).toInt().toShort()
                        t += dt
                    }
                    track.write(pcm, 0, pcm.size)
                }
            } catch (_: Throwable) {
            } finally {
                try { track.stop() } catch (_: Throwable) {}
                try { track.release() } catch (_: Throwable) {}
            }
        }, "SeaVR-Audio")
        thread?.start()
    }

    fun stop() {
        running.set(false)
        thread?.join(300)
        thread = null
    }

    fun playCastWhoosh(power: Float = 1f) {
        whooshPitch = 0.8f + power * 0.5f
        whooshEnv = (0.65f + power * 0.35f).coerceAtMost(1f)
    }

    fun playSplash(scale: Float = 1f) {
        splashScale = scale.coerceIn(0.4f, 1.8f)
        splashEnv = 1f
    }

    fun playBiteAlert() {
        biteEnv = 0.95f
        playSplash(0.95f)
    }

    fun playReelClick() {
        clickPulse = 1f
    }

    fun playCatchFanfare() {
        catchChimeTime = 0f
    }

    fun playLineSnap() {
        snapEnv = 1f
    }

    fun updateTension(tension: Float, pulling: Float) {
        lineTension = tension.coerceIn(0f, 1f)
        fishPulling = pulling.coerceIn(0f, 1f)
    }
}
