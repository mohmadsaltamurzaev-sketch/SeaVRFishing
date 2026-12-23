package com.seavrfishing.cardboard.vr

import android.content.Context
import android.graphics.*
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import android.util.Log
import com.seavrfishing.cardboard.engine.*
import com.seavrfishing.cardboard.game.FishSpecies
import com.seavrfishing.cardboard.game.FishingGame
import com.seavrfishing.cardboard.game.FishingPhase
import com.seavrfishing.cardboard.tracking.HandTrackingManager
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.*

/**
 * High-performance OpenGL ES 3.0 Cardboard VR Renderer:
 *  - Renders full 3D scene (sky dome, Gerstner ocean, wooden pier, distant lighthouse island,
 *    buoys, flapping seagulls, ambient fish school, flexible fishing rod + spinning reel,
 *    articulated 15-joint left & right VR hands with live MediaPipe tracking, catenary line,
 *    splash droplets, bobber, hooked/caught trophy fish, AND crisp Russian stereo HUD cards).
 *  - Supports true side-by-side Google Cardboard stereo viewport + Brown-Conrady barrel lens
 *    distortion FBO pass with chromatic aberration, OR clean full-screen Mono mode!
 */
class SeaVRRenderer(
    private val context: Context,
    private val headTracker: HeadTracker,
    private val handTracking: HandTrackingManager,
    val game: FishingGame
) : GLSurfaceView.Renderer {

    private val TAG = "SeaVRRenderer"

    @Volatile var cardboardStereo = true
    private var surfaceW = 1920
    private var surfaceH = 1080
    private var lastFrameNs = System.nanoTime()

    // Shaders
    private lateinit var litShader: LitMeshShader
    private lateinit var oceanShader: OceanShader
    private lateinit var skyShader: SkyShader
    private lateinit var lineShader: SimpleColorShader
    private lateinit var hudShader: HudQuadShader
    private lateinit var distortShader: CardboardDistortionShader

    // Blender 4.0 GLB models
    private lateinit var rodModel: GlbModel
    private lateinit var handRightModel: GlbModel
    private lateinit var handLeftModel: GlbModel
    private lateinit var bobberModel: GlbModel
    private lateinit var pierModel: GlbModel
    private lateinit var islandModel: GlbModel
    private lateinit var buoyModel: GlbModel
    private lateinit var gullModel: GlbModel
    private val fishModels = mutableMapOf<FishSpecies, GlbModel>()

    // Procedural meshes (Ocean grid, Sky dome, Fullscreen distortion quad, HUD quad, dynamic line & particles)
    private var oceanVao = 0
    private var oceanIdxCount = 0
    private var skyVao = 0
    private var skyVertCount = 0
    private var fsQuadVao = 0
    private var hudQuadVao = 0

    private var lineVao = 0
    private var lineVbo = 0
    private val linePoints = FloatArray(24 * 3)
    private val lineBuf: FloatBuffer = ByteBuffer.allocateDirect(linePoints.size * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    private var splashVao = 0
    private var splashVbo = 0
    private val splashPoints = FloatArray(96 * 3)
    private val splashBuf: FloatBuffer = ByteBuffer.allocateDirect(splashPoints.size * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()

    // Stereo offscreen FBO for Cardboard barrel distortion
    private var fboId = 0
    private var fboColorTex = 0
    private var fboDepthRb = 0

    // Crisp in-world Russian HUD texture (updated smoothly ~10Hz)
    private var hudTexId = 0
    private val hudBitmap = Bitmap.createBitmap(768, 224, Bitmap.Config.ARGB_8888)
    private val hudCanvas = Canvas(hudBitmap)
    private var hudUpdateAccum = 0f

    // Reusable matrices
    private val projMat = FloatArray(16)
    private val viewMat = FloatArray(16)
    private val vpMat = FloatArray(16)
    private val modelMat = FloatArray(16)
    private val tmpMat = FloatArray(16)
    private val rodWorldMat = FloatArray(16)
    private val rodTipWorld = Vec3(0.28f, 2.0f, -2.5f)

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDisable(GLES30.GL_CULL_FACE) // double-sided fins & thin cloth edges look crisp!
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        litShader = LitMeshShader()
        oceanShader = OceanShader()
        skyShader = SkyShader()
        lineShader = SimpleColorShader()
        hudShader = HudQuadShader()
        distortShader = CardboardDistortionShader()

        // Load every real Blender-exported GLB model
        rodModel = GlbLoader.loadFromAssets(context, "models/fishing_rod.glb")
        handRightModel = GlbLoader.loadFromAssets(context, "models/vr_hand_right.glb")
        handLeftModel = GlbLoader.loadFromAssets(context, "models/vr_hand_left.glb")
        bobberModel = GlbLoader.loadFromAssets(context, "models/bobber.glb")
        pierModel = GlbLoader.loadFromAssets(context, "models/wooden_pier.glb")
        islandModel = GlbLoader.loadFromAssets(context, "models/island_lighthouse.glb")
        buoyModel = GlbLoader.loadFromAssets(context, "models/buoy.glb")
        gullModel = GlbLoader.loadFromAssets(context, "models/seagull.glb")
        for (sp in FishSpecies.values()) {
            fishModels[sp] = GlbLoader.loadFromAssets(context, sp.modelAsset)
        }

        buildOceanMesh()
        buildSkyDome()
        buildFullscreenQuad()
        buildHudQuad()
        buildDynamicBuffers()
        initHudTexture()
        Log.i(TAG, "SeaVRRenderer created: all Blender GLB assets loaded into OpenGL ES 3.0")
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceW = width.coerceAtLeast(1)
        surfaceH = height.coerceAtLeast(1)
        rebuildFbo(surfaceW, surfaceH)
    }

    private fun rebuildFbo(w: Int, h: Int) {
        if (fboId != 0) {
            GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
            GLES30.glDeleteTextures(1, intArrayOf(fboColorTex), 0)
            GLES30.glDeleteRenderbuffers(1, intArrayOf(fboDepthRb), 0)
        }
        val fb = IntArray(1); GLES30.glGenFramebuffers(1, fb, 0); fboId = fb[0]
        val tx = IntArray(1); GLES30.glGenTextures(1, tx, 0); fboColorTex = tx[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboColorTex)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA, w, h, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        val rb = IntArray(1); GLES30.glGenRenderbuffers(1, rb, 0); fboDepthRb = rb[0]
        GLES30.glBindRenderbuffer(GLES30.GL_RENDERBUFFER, fboDepthRb)
        GLES30.glRenderbufferStorage(GLES30.GL_RENDERBUFFER, GLES30.GL_DEPTH_COMPONENT24, w, h)

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, fboColorTex, 0)
        GLES30.glFramebufferRenderbuffer(GLES30.GL_FRAMEBUFFER, GLES30.GL_DEPTH_ATTACHMENT, GLES30.GL_RENDERBUFFER, fboDepthRb)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    private fun buildOceanMesh() {
        val grid = 96
        val extent = 160f
        val verts = FloatArray((grid + 1) * (grid + 1) * 3)
        var ptr = 0
        for (iz in 0..grid) {
            val zNorm = iz / grid.toFloat() * 2f - 1f
            // Higher vertex density near the pier for crisp swells & bobber ripples!
            val z = sign(zNorm) * (abs(zNorm).pow(1.45f)) * extent
            for (ix in 0..grid) {
                val xNorm = ix / grid.toFloat() * 2f - 1f
                val x = sign(xNorm) * (abs(xNorm).pow(1.45f)) * extent
                verts[ptr++] = x
                verts[ptr++] = -0.85f
                verts[ptr++] = z
            }
        }
        val indices = IntArray(grid * grid * 6)
        var ip = 0
        val row = grid + 1
        for (iz in 0 until grid) {
            for (ix in 0 until grid) {
                val a = iz * row + ix
                val b = a + 1
                val c = a + row
                val d = c + 1
                indices[ip++] = a; indices[ip++] = c; indices[ip++] = b
                indices[ip++] = b; indices[ip++] = c; indices[ip++] = d
            }
        }
        oceanIdxCount = indices.size

        val vao = IntArray(1); GLES30.glGenVertexArrays(1, vao, 0); oceanVao = vao[0]
        GLES30.glBindVertexArray(oceanVao)
        val bufs = IntArray(2); GLES30.glGenBuffers(2, bufs, 0)

        val vb = ByteBuffer.allocateDirect(verts.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(verts)
        vb.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, bufs[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, verts.size * 4, vb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 0, 0)

        val ib = ByteBuffer.allocateDirect(indices.size * 4).order(ByteOrder.nativeOrder()).asIntBuffer().put(indices)
        ib.position(0)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, bufs[1])
        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, indices.size * 4, ib, GLES30.GL_STATIC_DRAW)
        GLES30.glBindVertexArray(0)
    }

    private fun buildSkyDome() {
        val stacks = 18
        val slices = 32
        val list = mutableListOf<Float>()
        for (i in 0 until stacks) {
            val phi0 = (i / stacks.toFloat() - 0.5f) * PI.toFloat()
            val phi1 = ((i + 1) / stacks.toFloat() - 0.5f) * PI.toFloat()
            for (j in 0 until slices) {
                val th0 = j / slices.toFloat() * PI.toFloat() * 2f
                val th1 = (j + 1) / slices.toFloat() * PI.toFloat() * 2f
                fun pt(p: Float, t: Float) = floatArrayOf(cos(p) * cos(t), sin(p), cos(p) * sin(t))
                val a = pt(phi0, th0); val b = pt(phi0, th1); val c = pt(phi1, th1); val d = pt(phi1, th0)
                list.addAll(a.toList()); list.addAll(b.toList()); list.addAll(c.toList())
                list.addAll(a.toList()); list.addAll(c.toList()); list.addAll(d.toList())
            }
        }
        skyVertCount = list.size / 3
        val data = list.toFloatArray()
        val vao = IntArray(1); GLES30.glGenVertexArrays(1, vao, 0); skyVao = vao[0]
        GLES30.glBindVertexArray(skyVao)
        val vbo = IntArray(1); GLES30.glGenBuffers(1, vbo, 0)
        val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(data)
        fb.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 0, 0)
        GLES30.glBindVertexArray(0)
    }

    private fun buildFullscreenQuad() {
        val data = floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f)
        val vao = IntArray(1); GLES30.glGenVertexArrays(1, vao, 0); fsQuadVao = vao[0]
        GLES30.glBindVertexArray(fsQuadVao)
        val vbo = IntArray(1); GLES30.glGenBuffers(1, vbo, 0)
        val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(data)
        fb.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 0, 0)
        GLES30.glBindVertexArray(0)
    }

    private fun buildHudQuad() {
        val data = floatArrayOf(
            -0.55f, -0.16f, 0f, 0f, 1f,
             0.55f, -0.16f, 0f, 1f, 1f,
            -0.55f,  0.16f, 0f, 0f, 0f,
             0.55f,  0.16f, 0f, 1f, 0f
        )
        val vao = IntArray(1); GLES30.glGenVertexArrays(1, vao, 0); hudQuadVao = vao[0]
        GLES30.glBindVertexArray(hudQuadVao)
        val vbo = IntArray(1); GLES30.glGenBuffers(1, vbo, 0)
        val fb = ByteBuffer.allocateDirect(data.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().put(data)
        fb.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo[0])
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb, GLES30.GL_STATIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 20, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 20, 12)
        GLES30.glBindVertexArray(0)
    }

    private fun buildDynamicBuffers() {
        val lv = IntArray(1); GLES30.glGenVertexArrays(1, lv, 0); lineVao = lv[0]
        val lb = IntArray(1); GLES30.glGenBuffers(1, lb, 0); lineVbo = lb[0]
        GLES30.glBindVertexArray(lineVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, lineVbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, linePoints.size * 4, null, GLES30.GL_DYNAMIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 0, 0)

        val sv = IntArray(1); GLES30.glGenVertexArrays(1, sv, 0); splashVao = sv[0]
        val sb = IntArray(1); GLES30.glGenBuffers(1, sb, 0); splashVbo = sb[0]
        GLES30.glBindVertexArray(splashVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, splashVbo)
        GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, splashPoints.size * 4, null, GLES30.GL_DYNAMIC_DRAW)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, 0, 0)
        GLES30.glBindVertexArray(0)
    }

    private fun initHudTexture() {
        val t = IntArray(1); GLES30.glGenTextures(1, t, 0); hudTexId = t[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        updateHudTexture()
    }

    private fun updateHudTexture() {
        val c = hudCanvas
        c.drawColor(Color.TRANSPARENT, PorterDuff.Mode.CLEAR)

        val bg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(156, 8, 22, 34)
            style = Paint.Style.FILL
        }
        val border = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = when (game.phase) {
                FishingPhase.BITE -> Color.argb(240, 255, 110, 64)
                FishingPhase.CAUGHT -> Color.argb(240, 86, 232, 180)
                else -> Color.argb(145, 94, 231, 223)
            }
            style = Paint.Style.STROKE
            strokeWidth = 4f
        }
        val rect = RectF(10f, 10f, 758f, 214f)
        c.drawRoundRect(rect, 32f, 32f, bg)
        c.drawRoundRect(rect, 32f, 32f, border)

        val titlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(94, 231, 223)
            textSize = 28f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }
        val bodyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            textSize = 33f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
            textAlign = Paint.Align.CENTER
        }
        val subPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(208, 228, 240)
            textSize = 24f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.NORMAL)
        }

        val tier = handTracking.latestFrame.tier
        c.drawText("● ${tier.labelRu}", 38f, 52f, titlePaint)
        subPaint.textAlign = Paint.Align.RIGHT
        c.drawText("Улов: ${game.catchCount}  •  Очки: ${game.score}", 730f, 52f, subPaint)

        c.drawText(game.statusTextRu, 384f, 118f, bodyPaint)

        // Dynamic tension / cast power progress bar
        if (game.phase == FishingPhase.FIGHTING || game.phase == FishingPhase.CAST_CHARGE) {
            val valPct = if (game.phase == FishingPhase.FIGHTING) game.lineTension else game.castPower
            val barBg = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(170, 255, 255, 255) }
            val barFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = when {
                    game.phase == FishingPhase.CAST_CHARGE -> Color.rgb(94, 231, 223)
                    valPct > 0.78f -> Color.rgb(255, 76, 62)
                    valPct > 0.50f -> Color.rgb(255, 196, 66)
                    else -> Color.rgb(68, 226, 152)
                }
            }
            c.drawRoundRect(RectF(84f, 154f, 684f, 184f), 15f, 15f, barBg)
            c.drawRoundRect(RectF(86f, 156f, 86f + 596f * valPct.coerceIn(0f, 1f), 182f), 13f, 13f, barFill)
        } else {
            subPaint.textAlign = Paint.Align.CENTER
            c.drawText("${game.timeOfDay.labelRu}  •  ${if (cardboardStereo) "Cardboard VR" else "Моно 3D"}", 384f, 178f, subPaint)
        }

        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hudTexId)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, hudBitmap, 0)
    }

    override fun onDrawFrame(gl: GL10?) {
        val now = System.nanoTime()
        val dt = ((now - lastFrameNs) / 1e9f).coerceIn(0.001f, 0.05f)
        lastFrameNs = now

        val hands = handTracking.latestFrame
        val aimDir = headTracker.getForwardDir()

        // Update fishing game world physics
        game.update(dt, hands, aimDir, rodTipWorld)

        // Update articulated hand phalanges & reel handle rotation
        applyHandArticulation(handRightModel, hands.rightHand, isRight = true)
        applyHandArticulation(handLeftModel, hands.leftHand, isRight = false)
        rodModel.getNode("Reel_Handle")?.extraRotX = game.reelSpinAngleDeg

        // Periodically refresh diegetic VR HUD canvas texture
        hudUpdateAccum += dt
        if (hudUpdateAccum >= 0.09f) {
            hudUpdateAccum = 0f
            updateHudTexture()
        }

        // Render scene into offscreen FBO (left + right stereo halves OR full mono)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glClearColor(0.05f, 0.12f, 0.22f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        if (cardboardStereo) {
            val halfW = surfaceW / 2
            val ipdHalf = 0.032f // 64mm interpupillary distance for realistic 3D depth!
            GLES30.glViewport(0, 0, halfW, surfaceH)
            renderEye(-ipdHalf, halfW.toFloat() / surfaceH.toFloat(), hands)
            GLES30.glViewport(halfW, 0, surfaceW - halfW, surfaceH)
            renderEye(ipdHalf, (surfaceW - halfW).toFloat() / surfaceH.toFloat(), hands)
        } else {
            GLES30.glViewport(0, 0, surfaceW, surfaceH)
            renderEye(0f, surfaceW.toFloat() / surfaceH.toFloat(), hands)
        }

        // Present offscreen FBO to screen with authentic Cardboard lens distortion shader
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, surfaceW, surfaceH)
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        distortShader.use(fboColorTex, cardboardStereo)
        GLES30.glBindVertexArray(fsQuadVao)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glBindVertexArray(0)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun renderEye(eyeOffsetX: Float, aspect: Float, hands: com.seavrfishing.cardboard.tracking.HandTrackingFrame) {
        val angles = headTracker.getViewAngles()
        val yaw = angles[0]
        val rightX = cos(yaw)
        val rightZ = -sin(yaw)

        val camPos = Vec3(
            rightX * eyeOffsetX,
            1.62f, // angler standing eye height on wooden pier!
            0.28f + rightZ * eyeOffsetX
        )

        Matrix.perspectiveM(projMat, 0, if (cardboardStereo) 78f else 62f, aspect, 0.08f, 380f)
        headTracker.buildViewMatrix(camPos.x, camPos.y, camPos.z, viewMat)
        Matrix.multiplyMM(vpMat, 0, projMat, 0, viewMat, 0)

        val tod = game.timeOfDay

        // 1. Sky Dome (disable depth test so xyww skybox always passes behind all geometry!)
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(false)
        skyShader.use(vpMat, tod.sunDir, tod.sunColor, tod.skyZenith, tod.skyHorizon, game.time)
        GLES30.glBindVertexArray(skyVao)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, skyVertCount)
        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)

        // 2. Animated Gerstner Ocean Surface
        oceanShader.use(
            vpMat, game.time, camPos, tod.sunDir, tod.sunColor,
            tod.skyZenith, tod.fogColor, tod.deepWater, tod.shallowWater,
            game.ripplePos, game.rippleAmp
        )
        GLES30.glBindVertexArray(oceanVao)
        GLES30.glDrawElements(GLES30.GL_TRIANGLES, oceanIdxCount, GLES30.GL_UNSIGNED_INT, 0)

        // 3. Blender GLB World Props (Pier, Lighthouse Island, Buoys, Seagulls, Fish School)
        litShader.use(vpMat, camPos, tod.sunDir, tod.sunColor, tod.skyHorizon, tod.fogColor, 0.0095f, game.time)

        // Wooden pier directly beneath angler's feet!
        Matrix.setIdentityM(modelMat, 0)
        pierModel.draw(modelMat, litShader)

        // Distant scenic lighthouse island
        Matrix.setIdentityM(modelMat, 0)
        Matrix.translateM(modelMat, 0, -26f, -0.8f, -108f)
        Matrix.rotateM(modelMat, 0, 22f, 0f, 1f, 0f)
        islandModel.draw(modelMat, litShader)

        // Bobbing channel buoys for crisp stereoscopic depth parallax!
        val buoyCoords = arrayOf(Pair(-12f, -22f), Pair(16f, -29f), Pair(-4f, -46f))
        for ((bx, bz) in buoyCoords) {
            val by = Math3D.oceanHeight(bx, bz, game.time)
            Matrix.setIdentityM(modelMat, 0)
            Matrix.translateM(modelMat, 0, bx, by, bz)
            Matrix.rotateM(modelMat, 0, sin(game.time * 1.3f + bx) * 9f, 0f, 0f, 1f)
            Matrix.rotateM(modelMat, 0, cos(game.time * 1.1f + bz) * 7f, 1f, 0f, 0f)
            buoyModel.draw(modelMat, litShader)
        }

        // Flapping seagulls circling lazily above the bay
        for (g in game.gulls) {
            val gx = cos(g.angle) * g.radius
            val gz = sin(g.angle) * g.radius - 28f
            val flap = sin(g.flapPhase) * 26f
            gullModel.getNode("Wing_L")?.extraRotZ = flap
            gullModel.getNode("Wing_R")?.extraRotZ = -flap
            Matrix.setIdentityM(modelMat, 0)
            Matrix.translateM(modelMat, 0, gx, g.height + sin(g.flapPhase * 0.5f) * 0.35f, gz)
            Matrix.rotateM(modelMat, 0, Math.toDegrees((-g.angle).toDouble()).toFloat(), 0f, 1f, 0f)
            Matrix.scaleM(modelMat, 0, 1.35f, 1.35f, 1.35f)
            gullModel.draw(modelMat, litShader)
        }

        // Ambient fish school swimming & leaping across the sea
        litShader.setFishSwim(0.055f)
        for (f in game.ambientFish) {
            val fm = fishModels[f.species] ?: continue
            fm.getNode("Fish_Tail")?.extraRotY = sin(game.time * 9f + f.angle) * 24f
            Matrix.setIdentityM(modelMat, 0)
            Matrix.translateM(modelMat, 0, f.pos.x, f.pos.y, f.pos.z)
            Matrix.rotateM(modelMat, 0, f.yawDeg, 0f, 1f, 0f)
            Matrix.rotateM(modelMat, 0, f.pitchDeg, 1f, 0f, 0f)
            Matrix.scaleM(modelMat, 0, f.species.baseScale, f.species.baseScale, f.species.baseScale)
            fm.draw(modelMat, litShader)
        }

        // Active hooked or caught trophy fish!
        val activeSp = game.activeFish ?: game.lastCatch?.species
        if (activeSp != null && (game.phase == FishingPhase.FIGHTING || game.phase == FishingPhase.CAUGHT)) {
            val fm = fishModels[activeSp]
            if (fm != null) {
                val wagSpeed = if (game.phase == FishingPhase.FIGHTING) 18f else 7f
                fm.getNode("Fish_Tail")?.extraRotY = sin(game.time * wagSpeed) * 32f
                litShader.setFishSwim(if (game.phase == FishingPhase.FIGHTING) 0.10f else 0.045f)
                Matrix.setIdentityM(modelMat, 0)
                Matrix.translateM(modelMat, 0, game.fishWorldPos.x, game.fishWorldPos.y, game.fishWorldPos.z)
                Matrix.rotateM(modelMat, 0, game.fishYawDeg, 0f, 1f, 0f)
                Matrix.rotateM(modelMat, 0, game.fishPitchDeg, 1f, 0f, 0f)
                val wScale = if (game.phase == FishingPhase.CAUGHT) activeSp.baseScale * 0.95f else activeSp.baseScale * 1.25f
                Matrix.scaleM(modelMat, 0, wScale, wScale, wScale)
                fm.draw(modelMat, litShader)
            }
        }
        litShader.setFishSwim(0f)

        // Bobber floating on the waves
        Matrix.setIdentityM(modelMat, 0)
        Matrix.translateM(modelMat, 0, game.bobberPos.x, game.bobberPos.y, game.bobberPos.z)
        Matrix.rotateM(modelMat, 0, sin(game.time * 3.1f) * 11f, 0f, 0f, 1f)
        Matrix.scaleM(modelMat, 0, 1.55f, 1.55f, 1.55f)
        bobberModel.draw(modelMat, litShader)

        // 4. First-person VR Fishing Rod + Articulated Left & Right Hands attached smoothly to player yaw!
        val rPos = if (hands.rightHand.detected) hands.rightHand.palmPos else Vec3(0.24f, -0.26f, -0.52f)
        val rPitch = if (hands.rightHand.detected) hands.rightHand.wristPitchDeg * 0.65f else 22f
        val rYaw = if (hands.rightHand.detected) -hands.rightHand.wristYawDeg * 0.45f else -6f
        val rRoll = if (hands.rightHand.detected) -hands.rightHand.wristRollDeg * 0.35f else 0f

        Matrix.setIdentityM(rodWorldMat, 0)
        Matrix.translateM(rodWorldMat, 0, 0f, 1.62f, 0.28f)
        Matrix.rotateM(rodWorldMat, 0, Math.toDegrees(yaw.toDouble()).toFloat(), 0f, 1f, 0f)
        Matrix.translateM(rodWorldMat, 0, rPos.x, rPos.y - 0.04f, rPos.z)
        Matrix.rotateM(rodWorldMat, 0, rYaw, 0f, 1f, 0f)
        Matrix.rotateM(rodWorldMat, 0, rPitch + game.rodPitchOffsetDeg, 1f, 0f, 0f)
        Matrix.rotateM(rodWorldMat, 0, rRoll, 0f, 0f, 1f)

        // Compute world rod tip (local z=-2.60 bent dynamically)
        val tipLocal = floatArrayOf(game.rodBendSide, -game.rodBendDown, -2.58f, 1f)
        val tipWorldArr = FloatArray(4)
        Matrix.multiplyMV(tipWorldArr, 0, rodWorldMat, 0, tipLocal, 0)
        rodTipWorld.set(tipWorldArr[0], tipWorldArr[1], tipWorldArr[2])

        litShader.setRodBendAmount(game.rodBendDown, game.rodBendSide)
        rodModel.draw(rodWorldMat, litShader)
        litShader.setRodBendAmount(0f, 0f)
        litShader.setRodBend(0f)

        // Right 3D VR Hand gripping the cork rod handle (seated over the reel seat!).
        Matrix.setIdentityM(modelMat, 0)
        Matrix.translateM(modelMat, 0, 0f, 1.62f, 0.28f)
        Matrix.rotateM(modelMat, 0, Math.toDegrees(yaw.toDouble()).toFloat(), 0f, 1f, 0f)
        Matrix.translateM(modelMat, 0, rPos.x + 0.004f, rPos.y - 0.025f, rPos.z - 0.09f)
        Matrix.rotateM(modelMat, 0, rYaw, 0f, 1f, 0f)
        Matrix.rotateM(modelMat, 0, rPitch + game.rodPitchOffsetDeg + 4f, 1f, 0f, 0f)
        Matrix.rotateM(modelMat, 0, -76f, 0f, 0f, 1f)
        handRightModel.draw(modelMat, litShader)

        // Left 3D VR Hand cranking the spinning reel (or following live MediaPipe left hand!)
        val lPos = if (hands.leftHand.detected) {
            hands.leftHand.palmPos
        } else {
            val crankRad = Math.toRadians(game.reelSpinAngleDeg.toDouble()).toFloat()
            Vec3(
                rPos.x - 0.068f,
                rPos.y - 0.105f + sin(crankRad) * 0.045f,
                rPos.z - 0.115f + cos(crankRad) * 0.045f
            )
        }
        Matrix.setIdentityM(modelMat, 0)
        Matrix.translateM(modelMat, 0, 0f, 1.62f, 0.28f)
        Matrix.rotateM(modelMat, 0, Math.toDegrees(yaw.toDouble()).toFloat(), 0f, 1f, 0f)
        Matrix.translateM(modelMat, 0, lPos.x, lPos.y, lPos.z)
        if (hands.leftHand.detected) {
            Matrix.rotateM(modelMat, 0, hands.leftHand.wristYawDeg * 0.4f, 0f, 1f, 0f)
            Matrix.rotateM(modelMat, 0, hands.leftHand.wristPitchDeg * 0.5f, 1f, 0f, 0f)
            Matrix.rotateM(modelMat, 0, hands.leftHand.wristRollDeg * 0.3f, 0f, 0f, 1f)
        } else {
            Matrix.rotateM(modelMat, 0, 14f, 1f, 0f, 0f)
            Matrix.rotateM(modelMat, 0, 62f, 0f, 0f, 1f)
        }
        handLeftModel.draw(modelMat, litShader)

        // 5. Dynamic Catenary Fishing Line (rod tip -> bobber)
        val sag = if (game.phase == FishingPhase.FIGHTING) 0.12f * (1f - game.lineTension) else 0.75f
        for (i in 0 until 24) {
            val t = i / 23f
            val lx = Math3D.lerp(rodTipWorld.x, game.bobberPos.x, t)
            val lz = Math3D.lerp(rodTipWorld.z, game.bobberPos.z, t)
            val ly = Math3D.lerp(rodTipWorld.y, game.bobberPos.y + 0.05f, t) - sin(t * PI.toFloat()) * sag
            linePoints[i * 3] = lx
            linePoints[i * 3 + 1] = ly
            linePoints[i * 3 + 2] = lz
        }
        lineBuf.clear(); lineBuf.put(linePoints); lineBuf.position(0)
        lineShader.use(vpMat, 0.78f, 0.96f, 1.0f, 0.85f)
        GLES30.glLineWidth(2.4f)
        GLES30.glBindVertexArray(lineVao)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, lineVbo)
        GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, linePoints.size * 4, lineBuf)
        GLES30.glDrawArrays(GLES30.GL_LINE_STRIP, 0, 24)

        // 6. Water Splash Spray Particles
        var spCount = 0
        for (p in game.splashParticles) {
            if (p.life > 0f) {
                splashPoints[spCount * 3] = p.pos.x
                splashPoints[spCount * 3 + 1] = p.pos.y
                splashPoints[spCount * 3 + 2] = p.pos.z
                spCount++
            }
        }
        if (spCount > 0) {
            splashBuf.clear(); splashBuf.put(splashPoints, 0, spCount * 3); splashBuf.position(0)
            lineShader.use(vpMat, 0.88f, 0.97f, 1.0f, 0.85f)
            GLES30.glBindVertexArray(splashVao)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, splashVbo)
            GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, 0, spCount * 12, splashBuf)
            GLES30.glDrawArrays(GLES30.GL_POINTS, 0, spCount)
        }
        GLES30.glBindVertexArray(0)

        // 7. In-World Floating Russian Stereo HUD Banner (visible crisply in both eyes!)
        Matrix.setIdentityM(modelMat, 0)
        Matrix.translateM(modelMat, 0, 0f, 2.38f, -2.55f)
        Matrix.rotateM(modelMat, 0, -10f, 1f, 0f, 0f)
        Matrix.multiplyMM(tmpMat, 0, vpMat, 0, modelMat, 0)
        GLES30.glDepthMask(false)
        hudShader.use(tmpMat, hudTexId, 0.96f)
        GLES30.glBindVertexArray(hudQuadVao)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glBindVertexArray(0)
        GLES30.glDepthMask(true)
    }

    private fun applyHandArticulation(model: GlbModel, hand: com.seavrfishing.cardboard.tracking.HandPoseState, isRight: Boolean) {
        val names = arrayOf("Thumb", "Index", "Middle", "Ring", "Pinky")
        for (f in 0..4) {
            for (j in 0..2) {
                val node = model.getNode("${names[f]}_$j") ?: continue
                val curl = if (hand.detected) {
                    hand.fingerCurlsDeg[f * 3 + j]
                } else {
                    // Natural gripping pose when holding fishing rod / cranking reel!
                    if (isRight) {
                        when (f) {
                            0 -> if (j == 0) 32f else 28f
                            else -> if (j == 0) 68f else 56f
                        }
                    } else {
                        if (game.phase == FishingPhase.FIGHTING || game.touchActionHeld) {
                            when (f) {
                                0 -> 36f
                                else -> 58f
                            }
                        } else {
                            when (f) {
                                0 -> 18f
                                else -> 26f + j * 8f
                            }
                        }
                    }
                }
                node.extraRotX = -curl
            }
        }
    }
}
