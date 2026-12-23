package com.seavrfishing.cardboard.game

import com.seavrfishing.cardboard.audio.SoundEngine
import com.seavrfishing.cardboard.engine.Math3D
import com.seavrfishing.cardboard.engine.Vec3
import com.seavrfishing.cardboard.tracking.HandTrackingFrame
import java.util.Random
import kotlin.math.*

enum class FishSpecies(
    val id: String,
    val nameRu: String,
    val modelAsset: String,
    val minKg: Float,
    val maxKg: Float,
    val fightStrength: Float,
    val rarityWeight: Float,
    val baseScale: Float,
    val pointsPerKg: Int
) {
    SNAPPER("snapper", "Морской окунь", "models/fish_snapper.glb", 1.2f, 4.8f, 0.42f, 34f, 1.0f, 30),
    SALMON("salmon", "Серебристый лосось", "models/fish_salmon.glb", 2.8f, 9.5f, 0.58f, 28f, 1.05f, 42),
    DORADO("dorado", "Золотой дорадо", "models/fish_dorado.glb", 4.5f, 14.0f, 0.72f, 20f, 1.08f, 60),
    TUNA("tuna", "Синепёрый тунец", "models/fish_tuna.glb", 9.0f, 34.0f, 0.88f, 13f, 1.12f, 85),
    MARLIN("marlin", "Королевский марлин", "models/fish_marlin.glb", 28.0f, 92.0f, 1.00f, 5f, 1.15f, 130)
}

enum class FishingPhase {
    READY,
    CAST_CHARGE,
    IN_FLIGHT,
    WAITING,
    NIBBLE,
    BITE,
    FIGHTING,
    CAUGHT,
    SNAPPED
}

enum class TimeOfDay(
    val labelRu: String,
    val sunDir: Vec3,
    val sunColor: Vec3,
    val skyZenith: Vec3,
    val skyHorizon: Vec3,
    val fogColor: Vec3,
    val deepWater: Vec3,
    val shallowWater: Vec3
) {
    GOLDEN_SUNSET(
        "Золотой закат",
        Vec3(-0.38f, 0.22f, -0.90f).normalized(),
        Vec3(1.15f, 0.72f, 0.42f),
        Vec3(0.14f, 0.26f, 0.54f),
        Vec3(0.95f, 0.58f, 0.38f),
        Vec3(0.76f, 0.52f, 0.46f),
        Vec3(0.03f, 0.14f, 0.26f),
        Vec3(0.08f, 0.34f, 0.42f)
    ),
    BRIGHT_MORNING(
        "Солнечное утро",
        Vec3(0.45f, 0.52f, -0.72f).normalized(),
        Vec3(1.12f, 1.02f, 0.88f),
        Vec3(0.15f, 0.42f, 0.82f),
        Vec3(0.76f, 0.86f, 0.96f),
        Vec3(0.68f, 0.80f, 0.90f),
        Vec3(0.02f, 0.18f, 0.36f),
        Vec3(0.06f, 0.48f, 0.58f)
    ),
    TROPICAL_NOON(
        "Бирюзовый полдень",
        Vec3(-0.18f, 0.78f, -0.58f).normalized(),
        Vec3(1.10f, 1.08f, 1.00f),
        Vec3(0.10f, 0.46f, 0.88f),
        Vec3(0.68f, 0.88f, 0.98f),
        Vec3(0.62f, 0.84f, 0.94f),
        Vec3(0.01f, 0.24f, 0.46f),
        Vec3(0.05f, 0.58f, 0.66f)
    )
}

data class AmbientFish(
    val species: FishSpecies,
    var angle: Float,
    var radius: Float,
    var speed: Float,
    var depthOffset: Float,
    var jumpPhase: Float,
    var jumpCooldown: Float,
    var pos: Vec3 = Vec3(),
    var yawDeg: Float = 0f,
    var pitchDeg: Float = 0f
)

data class SplashParticle(
    var pos: Vec3 = Vec3(),
    var vel: Vec3 = Vec3(),
    var life: Float = 0f,
    var maxLife: Float = 1f
)

data class SeagullState(
    var angle: Float,
    var radius: Float,
    var height: Float,
    var speed: Float,
    var flapPhase: Float
)

data class CatchRecord(
    val species: FishSpecies,
    val weightKg: Float,
    val points: Int
)

/**
 * Core sea fishing game simulation:
 *  - Projectile cast physics & catenary line anchor
 *  - Realistic cantilever rod bend under line tension
 *  - Dynamic fish school swimming + leaping breaches
 *  - Bite -> hook set -> fight stamina & run bursts -> trophy display
 */
class FishingGame(private val sound: SoundEngine) {
    private val rng = Random(2026)

    var time = 0f
        private set
    var phase = FishingPhase.READY
        private set
    var timeOfDay = TimeOfDay.GOLDEN_SUNSET
        private set

    // Player stats
    var score = 0
        private set
    var catchCount = 0
        private set
    var bestWeightKg = 0f
        private set
    var lastCatch: CatchRecord? = null
        private set

    // Bobber & fishing line state
    val bobberPos = Vec3(0.18f, 0.8f, -2.5f)
    private val bobberVel = Vec3()
    var lineLengthM = 1.6f
        private set
    var castPower = 0f
        private set

    // Fight & bite state
    private var waitTimer = 0f
    private var phaseTimer = 0f
    var activeFish: FishSpecies? = null
        private set
    var activeWeightKg = 0f
        private set
    var fishWorldPos = Vec3(0f, -1.2f, -12f)
        private set
    var fishYawDeg = 0f
        private set
    var fishPitchDeg = 0f
        private set
    var fishJumpY = 0f
        private set
    var lineTension = 0f
        private set
    var fishPulling = 0f
        private set
    private var fishStamina = 1f
    private var fishBurstTimer = 0f
    private var reelClickAccum = 0f

    // Rod physical animation
    var rodBendDown = 0.08f
        private set
    var rodBendSide = 0f
        private set
    var rodPitchOffsetDeg = 0f
        private set
    var reelSpinAngleDeg = 0f
        private set

    // Ocean ripple around bobber/fish
    val ripplePos = Vec3(0f, -0.85f, -10f)
    var rippleAmp = 0.15f
        private set

    // Status message (Russian, rendered cleanly inside VR HUD!)
    var statusTextRu = "Взмахните рукой или удерживайте экран для заброса"
        private set

    // Callbacks for haptics on Android Activity
    var onHapticPulse: ((durationMs: Long, amplitude: Int) -> Unit)? = null

    // Ambient living sea world
    val ambientFish = mutableListOf<AmbientFish>()
    val gulls = mutableListOf<SeagullState>()
    val splashParticles = Array(96) { SplashParticle() }
    private var nextParticle = 0

    // Touch / button control inputs updated by MainActivity
    @Volatile var touchActionHeld = false
    @Volatile var pendingCastRelease = false
    @Volatile var pendingHookOrDismiss = false

    init {
        val pool = FishSpecies.values()
        for (i in 0 until 14) {
            val sp = pool[i % pool.size]
            ambientFish.add(
                AmbientFish(
                    species = sp,
                    angle = rng.nextFloat() * PI.toFloat() * 2f,
                    radius = 7.5f + rng.nextFloat() * 22f,
                    speed = (0.14f + rng.nextFloat() * 0.24f) * (if (i % 2 == 0) 1f else -1f),
                    depthOffset = -0.35f - rng.nextFloat() * 0.65f,
                    jumpPhase = -1f,
                    jumpCooldown = 3f + rng.nextFloat() * 14f
                )
            )
        }
        for (i in 0 until 5) {
            gulls.add(
                SeagullState(
                    angle = i * 1.25f,
                    radius = 16f + rng.nextFloat() * 18f,
                    height = 8f + rng.nextFloat() * 8f,
                    speed = 0.16f + rng.nextFloat() * 0.14f,
                    flapPhase = rng.nextFloat() * 6.28f
                )
            )
        }
    }

    fun cycleTimeOfDay() {
        val all = TimeOfDay.values()
        timeOfDay = all[(timeOfDay.ordinal + 1) % all.size]
    }

    fun triggerCastOrAction(powerHint: Float = 0.78f, aimDir: FloatArray) {
        when (phase) {
            FishingPhase.READY -> launchCast(powerHint, aimDir)
            FishingPhase.BITE, FishingPhase.NIBBLE -> attemptHookSet()
            FishingPhase.CAUGHT, FishingPhase.SNAPPED -> resetToReady()
            else -> {}
        }
    }

    private fun launchCast(power: Float, aimDir: FloatArray) {
        val p = Math3D.clamp(power, 0.35f, 1.0f)
        castPower = p
        phase = FishingPhase.IN_FLIGHT
        phaseTimer = 0f
        bobberPos.set(0.24f, 1.55f, -2.1f)
        val horizSpeed = 6.2f + p * 11.5f
        val yaw = atan2(-aimDir[0].toDouble(), -aimDir[2].toDouble()).toFloat()
        bobberVel.set(
            -sin(yaw) * horizSpeed,
            3.6f + p * 4.4f,
            -cos(yaw) * horizSpeed
        )
        sound.playCastWhoosh(p)
        onHapticPulse?.invoke(45, 160)
        statusTextRu = "Летит! Ждите всплеска..."
    }

    private fun attemptHookSet() {
        val sp = activeFish ?: pickRandomSpecies()
        activeFish = sp
        activeWeightKg = Math3D.lerp(sp.minKg, sp.maxKg, rng.nextFloat().pow(1.45f))
        fishStamina = 0.85f + sp.fightStrength * 0.35f
        fishBurstTimer = 1.6f + rng.nextFloat() * 1.6f
        lineTension = 0.42f
        phase = FishingPhase.FIGHTING
        phaseTimer = 0f
        spawnSplash(bobberPos.x, Math3D.oceanHeight(bobberPos.x, bobberPos.z, time), bobberPos.z, 26, 1.4f)
        sound.playSplash(1.35f)
        onHapticPulse?.invoke(110, 255)
        statusTextRu = "ПОДСЕЧКА! Тяните катушку — следите за натяжением!"
    }

    fun resetToReady() {
        phase = FishingPhase.READY
        activeFish = null
        lineTension = 0f
        fishPulling = 0f
        castPower = 0f
        phaseTimer = 0f
        statusTextRu = "Взмахните рукой или удерживайте экран для заброса"
    }

    private fun pickRandomSpecies(): FishSpecies {
        val total = FishSpecies.values().sumOf { it.rarityWeight.toDouble() }.toFloat()
        var r = rng.nextFloat() * total
        for (sp in FishSpecies.values()) {
            r -= sp.rarityWeight
            if (r <= 0f) return sp
        }
        return FishSpecies.SALMON
    }

    fun spawnSplash(x: Float, y: Float, z: Float, count: Int, strength: Float) {
        ripplePos.set(x, y, z)
        rippleAmp = max(rippleAmp, 0.85f * strength.coerceIn(0.4f, 1.5f))
        for (i in 0 until count) {
            val p = splashParticles[nextParticle]
            nextParticle = (nextParticle + 1) % splashParticles.size
            val ang = rng.nextFloat() * 6.28318f
            val spd = (0.8f + rng.nextFloat() * 2.8f) * strength
            p.pos.set(x, y + 0.05f, z)
            p.vel.set(cos(ang) * spd, (2.2f + rng.nextFloat() * 3.8f) * strength, sin(ang) * spd)
            p.maxLife = 0.55f + rng.nextFloat() * 0.65f
            p.life = p.maxLife
        }
    }

    fun update(dt: Float, hands: HandTrackingFrame, aimDir: FloatArray, rodTipWorld: Vec3) {
        val safeDt = dt.coerceIn(0.001f, 0.05f)
        time += safeDt
        phaseTimer += safeDt
        rippleAmp = max(0.12f, rippleAmp - safeDt * 0.45f)

        // Update ambient swimming & leaping ocean fish
        for (f in ambientFish) {
            f.angle += f.speed * safeDt / f.radius * 5.0f
            val nx = sin(f.angle) * f.radius
            val nz = -abs(cos(f.angle)) * f.radius - 4.5f
            val seaY = Math3D.oceanHeight(nx, nz, time)
            var y = seaY + f.depthOffset
            var pitch = 0f

            if (f.jumpPhase >= 0f) {
                f.jumpPhase += safeDt * 1.15f
                if (f.jumpPhase <= 1f) {
                    val arc = sin(f.jumpPhase * PI.toFloat())
                    y = seaY + arc * (2.2f + f.species.baseScale * 0.8f)
                    pitch = cos(f.jumpPhase * PI.toFloat()) * 48f
                    if (f.jumpPhase > 0.05f && f.jumpPhase < 0.09f) {
                        spawnSplash(nx, seaY, nz, 8, 0.65f)
                    }
                } else {
                    f.jumpPhase = -1f
                    f.jumpCooldown = 8f + rng.nextFloat() * 18f
                    spawnSplash(nx, seaY, nz, 12, 0.9f)
                }
            } else {
                f.jumpCooldown -= safeDt
                if (f.jumpCooldown <= 0f) {
                    f.jumpPhase = 0f
                }
            }
            val dx = nx - f.pos.x
            val dz = nz - f.pos.z
            if (dx * dx + dz * dz > 1e-5f) {
                f.yawDeg = Math.toDegrees(atan2(-dx.toDouble(), -dz.toDouble())).toFloat()
            }
            f.pos.set(nx, y, nz)
            f.pitchDeg = pitch
        }

        // Update soaring coastal seagulls
        for (g in gulls) {
            g.angle += g.speed * safeDt
            g.flapPhase += safeDt * 3.8f
        }

        // Update splash droplets physics
        for (p in splashParticles) {
            if (p.life > 0f) {
                p.life -= safeDt
                p.vel.y -= 9.81f * safeDt
                p.pos.x += p.vel.x * safeDt
                p.pos.y += p.vel.y * safeDt
                p.pos.z += p.vel.z * safeDt
            }
        }

        // Process pending dismiss/hook tap
        if (pendingHookOrDismiss) {
            pendingHookOrDismiss = false
            if (phase == FishingPhase.BITE || phase == FishingPhase.NIBBLE) {
                attemptHookSet()
            } else if (phase == FishingPhase.CAUGHT || phase == FishingPhase.SNAPPED) {
                resetToReady()
            }
        }

        // Combined reel input: MediaPipe circular crank OR pinch OR screen hold
        val aiReelRate = hands.reelAngularVel
        val isReeling = aiReelRate > 0.65f || (touchActionHeld && (phase == FishingPhase.WAITING || phase == FishingPhase.FIGHTING))
        val reelRate = when {
            aiReelRate > 0.65f -> (aiReelRate / 6.0f).coerceIn(0.4f, 2.2f)
            isReeling -> 1.35f
            else -> 0f
        }

        if (isReeling && (phase == FishingPhase.WAITING || phase == FishingPhase.FIGHTING || phase == FishingPhase.NIBBLE || phase == FishingPhase.BITE)) {
            reelSpinAngleDeg = (reelSpinAngleDeg + reelRate * 340f * safeDt) % 360f
            reelClickAccum += reelRate * safeDt
            if (reelClickAccum > 0.13f) {
                reelClickAccum = 0f
                sound.playReelClick()
            }
        }

        // Core Fishing State Machine
        var targetBendDown = 0.08f
        var targetBendSide = 0f
        var targetRodPitch = 0f

        when (phase) {
            FishingPhase.READY -> {
                // Bobber hangs gently beneath rod tip!
                val sway = sin(time * 2.2f) * 0.07f
                bobberPos.set(rodTipWorld.x + sway, rodTipWorld.y - 0.85f, rodTipWorld.z)
                lineLengthM = 0.85f
                if (hands.castImpulseEvent > 0.1f) {
                    launchCast(hands.castImpulseEvent, aimDir)
                } else if (touchActionHeld) {
                    phase = FishingPhase.CAST_CHARGE
                    castPower = 0.15f
                    statusTextRu = "Замах! Отпустите для заброса..."
                }
            }

            FishingPhase.CAST_CHARGE -> {
                castPower = (castPower + safeDt * 0.92f).coerceAtMost(1.0f)
                targetRodPitch = 28f * castPower
                targetBendDown = -0.18f * castPower
                bobberPos.set(rodTipWorld.x, rodTipWorld.y - 0.72f, rodTipWorld.z + 0.15f * castPower)
                if (pendingCastRelease || !touchActionHeld) {
                    pendingCastRelease = false
                    launchCast(castPower.coerceAtLeast(0.38f), aimDir)
                }
            }

            FishingPhase.IN_FLIGHT -> {
                bobberVel.y -= 9.81f * safeDt
                bobberVel.x *= (1f - 0.18f * safeDt)
                bobberVel.z *= (1f - 0.18f * safeDt)
                bobberPos.x += bobberVel.x * safeDt
                bobberPos.y += bobberVel.y * safeDt
                bobberPos.z += bobberVel.z * safeDt
                targetRodPitch = -14f * exp(-phaseTimer * 3f)
                targetBendDown = 0.25f * exp(-phaseTimer * 3.5f)
                val seaY = Math3D.oceanHeight(bobberPos.x, bobberPos.z, time)
                if (bobberPos.y <= seaY) {
                    bobberPos.y = seaY
                    spawnSplash(bobberPos.x, seaY, bobberPos.z, 22, 1.0f)
                    sound.playSplash(1.0f)
                    phase = FishingPhase.WAITING
                    phaseTimer = 0f
                    waitTimer = 3.0f + rng.nextFloat() * 4.5f
                    activeFish = pickRandomSpecies()
                    lineLengthM = (bobberPos - rodTipWorld).length()
                    statusTextRu = "Ждём поклёвку... Смотрите на поплавок!"
                }
            }

            FishingPhase.WAITING -> {
                val seaY = Math3D.oceanHeight(bobberPos.x, bobberPos.z, time)
                bobberPos.y = seaY + sin(time * 2.8f) * 0.025f
                ripplePos.set(bobberPos.x, seaY, bobberPos.z)
                targetBendDown = 0.12f

                // Slowly retrieve bobber if player reels while waiting
                if (isReeling) {
                    val toPlayer = Vec3(0f - bobberPos.x, 0f, -1.8f - bobberPos.z)
                    val dist = toPlayer.length()
                    if (dist < 3.4f) {
                        resetToReady()
                    } else {
                        val n = toPlayer.normalized()
                        bobberPos.x += n.x * reelRate * 2.2f * safeDt
                        bobberPos.z += n.z * reelRate * 2.2f * safeDt
                    }
                }
                lineLengthM = (bobberPos - rodTipWorld).length()

                waitTimer -= safeDt
                if (waitTimer <= 0f) {
                    phase = FishingPhase.NIBBLE
                    phaseTimer = 0f
                    rippleAmp = 0.65f
                    statusTextRu = "Осторожно клюёт..."
                }
            }

            FishingPhase.NIBBLE -> {
                val seaY = Math3D.oceanHeight(bobberPos.x, bobberPos.z, time)
                val dip = abs(sin(phaseTimer * 7.5f)) * 0.14f
                bobberPos.y = seaY - dip
                ripplePos.set(bobberPos.x, seaY, bobberPos.z)
                targetBendDown = 0.22f + dip * 0.9f
                if (hands.hookSetEvent) attemptHookSet()
                if (phaseTimer > 1.7f) {
                    phase = FishingPhase.BITE
                    phaseTimer = 0f
                    spawnSplash(bobberPos.x, seaY, bobberPos.z, 18, 1.0f)
                    sound.playBiteAlert()
                    onHapticPulse?.invoke(160, 230)
                    statusTextRu = "КЛЮЁТ!! Дёрните удочку вверх или нажмите!"
                }
            }

            FishingPhase.BITE -> {
                val seaY = Math3D.oceanHeight(bobberPos.x, bobberPos.z, time)
                bobberPos.y = seaY - 0.22f - sin(phaseTimer * 18f) * 0.06f
                ripplePos.set(bobberPos.x, seaY, bobberPos.z)
                rippleAmp = 0.95f
                targetBendDown = 0.48f + sin(phaseTimer * 16f) * 0.12f
                if (hands.hookSetEvent) {
                    attemptHookSet()
                } else if (phaseTimer > 3.6f) {
                    // Missed bite — gently go back to waiting
                    phase = FishingPhase.WAITING
                    waitTimer = 3.5f + rng.nextFloat() * 3.0f
                    statusTextRu = "Сорвалась... Ждём новую поклёвку!"
                }
            }

            FishingPhase.FIGHTING -> {
                val sp = activeFish ?: FishSpecies.SALMON
                // Dynamic run burst cycle so player plays with tension!
                fishBurstTimer -= safeDt
                if (fishBurstTimer <= 0f) {
                    if (fishPulling > 0.4f) {
                        fishPulling = 0.15f
                        fishBurstTimer = 1.6f + rng.nextFloat() * 1.6f
                    } else {
                        fishPulling = 0.72f + sp.fightStrength * 0.30f
                        fishBurstTimer = 1.1f + rng.nextFloat() * 1.2f
                        if (rng.nextFloat() < 0.55f) {
                            fishJumpY = 0.01f
                            spawnSplash(bobberPos.x, Math3D.oceanHeight(bobberPos.x, bobberPos.z, time), bobberPos.z, 22, 1.35f)
                            sound.playSplash(1.25f)
                        }
                    }
                }

                // Fish stamina drains when player maintains healthy tension!
                val pullMult = if (fishPulling > 0.45f) 1.35f else 0.35f
                if (isReeling) {
                    lineTension = (lineTension + (0.42f * pullMult + sp.fightStrength * 0.18f) * safeDt).coerceAtMost(1.0f)
                } else {
                    lineTension = (lineTension - (if (fishPulling > 0.45f) 0.06f else 0.38f) * safeDt).coerceAtLeast(0.18f)
                }

                // Move fish side-to-side fighting!
                val toPier = Vec3(0f - bobberPos.x, 0f, -1.9f - bobberPos.z)
                val dist = toPier.length()
                val dirToPier = toPier.normalized()
                val side = Vec3(-dirToPier.z, 0f, dirToPier.x)
                val zig = sin(time * (2.6f + fishPulling * 2.4f)) * (1.8f + sp.fightStrength * 2.2f)
                bobberPos.x += side.x * zig * safeDt
                bobberPos.z += side.z * zig * safeDt

                if (isReeling && lineTension < 0.94f) {
                    val netSpeed = (2.6f + reelRate * 2.0f) - fishPulling * (1.5f + sp.fightStrength * 1.4f)
                    bobberPos.x += dirToPier.x * netSpeed * safeDt
                    bobberPos.z += dirToPier.z * netSpeed * safeDt
                } else if (fishPulling > 0.45f) {
                    bobberPos.x -= dirToPier.x * 1.4f * sp.fightStrength * safeDt
                    bobberPos.z -= dirToPier.z * 1.4f * sp.fightStrength * safeDt
                }
                bobberPos.z = bobberPos.z.coerceIn(-34f, -1.95f)
                bobberPos.x = bobberPos.x.coerceIn(-16f, 16f)

                val seaY = Math3D.oceanHeight(bobberPos.x, bobberPos.z, time)
                // Thrashing jump arc
                var leapOffset = 0f
                if (fishJumpY > 0f) {
                    fishJumpY += safeDt * 1.45f
                    if (fishJumpY < 1f) {
                        leapOffset = sin(fishJumpY * PI.toFloat()) * (1.7f + sp.baseScale * 0.6f)
                        fishPitchDeg = cos(fishJumpY * PI.toFloat()) * 46f
                    } else {
                        fishJumpY = 0f
                        fishPitchDeg = 0f
                        spawnSplash(bobberPos.x, seaY, bobberPos.z, 16, 1.0f)
                        sound.playSplash(1.0f)
                    }
                } else {
                    fishPitchDeg = -10f
                }

                bobberPos.y = seaY + leapOffset * 0.45f
                fishWorldPos.set(bobberPos.x, seaY - 0.12f + leapOffset, bobberPos.z)
                fishYawDeg = Math.toDegrees(atan2(-zig.toDouble(), -1.5)).toFloat()
                ripplePos.set(bobberPos.x, seaY, bobberPos.z)
                rippleAmp = 0.85f

                // Dynamic flexing rod curve matches fight force!
                targetBendDown = 0.42f + lineTension * 0.78f + sin(time * 18f) * 0.04f * fishPulling
                targetBendSide = Math3D.clamp(bobberPos.x * 0.045f, -0.35f, 0.35f)
                targetRodPitch = 10f + lineTension * 10f
                lineLengthM = (bobberPos - rodTipWorld).length()

                if (lineTension > 0.78f) {
                    statusTextRu = "ОПАСНО! Ослабьте катушку — леска звенит!"
                } else if (fishPulling > 0.5f) {
                    statusTextRu = "${sp.nameRu} рвётся! Держите баланс!"
                } else {
                    statusTextRu = "Тяните! Осталось ${"%.1f".format(dist)} м"
                }

                if (lineTension >= 0.99f) {
                    phase = FishingPhase.SNAPPED
                    phaseTimer = 0f
                    lineTension = 0f
                    fishPulling = 0f
                    sound.playLineSnap()
                    onHapticPulse?.invoke(220, 255)
                    statusTextRu = "ОБРЫВ ЛЕСКИ! Нажмите для нового заброса"
                } else if (dist < 2.8f) {
                    // Landed trophy fish!
                    val pts = (activeWeightKg * sp.pointsPerKg).toInt().coerceAtLeast(10)
                    score += pts
                    catchCount++
                    if (activeWeightKg > bestWeightKg) bestWeightKg = activeWeightKg
                    lastCatch = CatchRecord(sp, activeWeightKg, pts)
                    phase = FishingPhase.CAUGHT
                    phaseTimer = 0f
                    lineTension = 0f
                    fishPulling = 0f
                    spawnSplash(bobberPos.x, seaY, bobberPos.z, 30, 1.3f)
                    sound.playCatchFanfare()
                    onHapticPulse?.invoke(180, 220)
                    statusTextRu = "УЛОВ: ${sp.nameRu} • ${"%.1f".format(activeWeightKg)} кг (+${pts})"
                }
            }

            FishingPhase.CAUGHT -> {
                // Present glistening 3D trophy fish right in front of angler's VR eyes!
                val hover = sin(time * 2.2f) * 0.04f
                fishWorldPos.set(0f, 1.50f + hover, -1.35f)
                fishYawDeg = time * 42f
                fishPitchDeg = sin(time * 1.8f) * 8f
                bobberPos.set(rodTipWorld.x, rodTipWorld.y - 0.55f, rodTipWorld.z)
                if (phaseTimer > 6.5f) {
                    resetToReady()
                }
            }

            FishingPhase.SNAPPED -> {
                bobberPos.set(rodTipWorld.x, rodTipWorld.y - 0.85f, rodTipWorld.z)
                if (phaseTimer > 3.5f) resetToReady()
            }
        }

        rodBendDown = Math3D.lerp(rodBendDown, targetBendDown, (safeDt * 9f).coerceAtMost(1f))
        rodBendSide = Math3D.lerp(rodBendSide, targetBendSide, (safeDt * 8f).coerceAtMost(1f))
        rodPitchOffsetDeg = Math3D.lerp(rodPitchOffsetDeg, targetRodPitch, (safeDt * 7f).coerceAtMost(1f))
        sound.updateTension(lineTension, fishPulling)
    }
}
