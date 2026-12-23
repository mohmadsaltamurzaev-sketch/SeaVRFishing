package com.seavrfishing.cardboard.engine

import android.content.Context
import android.graphics.BitmapFactory
import android.opengl.GLES30
import android.opengl.GLUtils
import android.opengl.Matrix
import android.util.Log
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.ShortBuffer
import kotlin.math.cos
import kotlin.math.sin

/**
 * Lightweight, zero-dependency binary glTF 2.0 (.glb) loader for Blender 4.x exports.
 * Supports node hierarchies, local animation overrides per named node,
 * embedded PNG baseColor textures, PBR scalar factors, and indexed/non-indexed meshes.
 */
class GlbModel(
    val name: String,
    val nodes: List<GlbNode>,
    val rootNodes: List<GlbNode>,
    val nodeByName: Map<String, GlbNode>,
    private val textureIds: List<Int>
) {
    private val tempMat = FloatArray(16)

    fun getNode(name: String): GlbNode? = nodeByName[name]

    /**
     * Draw entire hierarchy starting from root nodes with optional per-node shader hook.
     */
    fun draw(
        parentWorldMatrix: FloatArray,
        shader: LitMeshShader,
        nodeOverride: ((GlbNode, FloatArray) -> Unit)? = null
    ) {
        for (root in rootNodes) {
            drawNode(root, parentWorldMatrix, shader, nodeOverride)
        }
    }

    private fun drawNode(
        node: GlbNode,
        parentWorld: FloatArray,
        shader: LitMeshShader,
        nodeOverride: ((GlbNode, FloatArray) -> Unit)?
    ) {
        val local = node.computeLocalMatrix(tempMat)
        Matrix.multiplyMM(node.worldMatrix, 0, parentWorld, 0, local, 0)
        nodeOverride?.invoke(node, node.worldMatrix)

        val mesh = node.mesh
        if (mesh != null) {
            for (prim in mesh.primitives) {
                shader.bindMaterial(prim.material, prim.textureId)
                shader.setModelMatrix(node.worldMatrix)
                shader.setRodBend(if (node.name.contains("Rod_Blank") || node.name.contains("Rod_Guides") || node.name.contains("Rod_Wraps")) 1f else 0f)
                GLES30.glBindVertexArray(prim.vao)
                if (prim.indexed) {
                    GLES30.glDrawElements(GLES30.GL_TRIANGLES, prim.count, prim.indexType, 0)
                } else {
                    GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, prim.count)
                }
            }
        }
        for (child in node.children) {
            drawNode(child, node.worldMatrix, shader, nodeOverride)
        }
    }

    fun release() {
        val arr = IntArray(1)
        for (n in nodes) {
            n.mesh?.primitives?.forEach { p ->
                arr[0] = p.vao; GLES30.glDeleteVertexArrays(1, arr, 0)
                p.vbos.forEach { v -> arr[0] = v; GLES30.glDeleteBuffers(1, arr, 0) }
            }
        }
        if (textureIds.isNotEmpty()) {
            GLES30.glDeleteTextures(textureIds.size, textureIds.toIntArray(), 0)
        }
    }
}

class GlbMaterial(
    val baseColor: FloatArray = floatArrayOf(1f, 1f, 1f, 1f),
    val metallic: Float = 0f,
    val roughness: Float = 0.5f,
    val emission: FloatArray = floatArrayOf(0f, 0f, 0f),
    val emissionStrength: Float = 0f,
    val textureIndex: Int = -1
)

class GlbPrimitive(
    val vao: Int,
    val vbos: IntArray,
    val count: Int,
    val indexed: Boolean,
    val indexType: Int,
    val material: GlbMaterial,
    val textureId: Int
)

class GlbMesh(val primitives: List<GlbPrimitive>)

class GlbNode(
    val name: String,
    val baseMatrix: FloatArray,
    val basePos: FloatArray,
    val baseRot: FloatArray, // quaternion xyzw
    val baseScale: FloatArray,
    val hasMatrix: Boolean,
    val mesh: GlbMesh?,
    val children: MutableList<GlbNode> = mutableListOf()
) {
    val worldMatrix = FloatArray(16)
    // Dynamic animation overrides (Euler degrees applied around node's local pivot!)
    var extraRotX = 0f
    var extraRotY = 0f
    var extraRotZ = 0f
    var extraOffsetX = 0f
    var extraOffsetY = 0f
    var extraOffsetZ = 0f
    var dynamicScale = 1f
    var dynamicEmissionBoost = 0f

    private val rotMat = FloatArray(16)
    private val tmpA = FloatArray(16)

    fun computeLocalMatrix(out: FloatArray): FloatArray {
        if (hasMatrix) {
            System.arraycopy(baseMatrix, 0, out, 0, 16)
        } else {
            Matrix.setIdentityM(out, 0)
            Matrix.translateM(out, 0, basePos[0] + extraOffsetX, basePos[1] + extraOffsetY, basePos[2] + extraOffsetZ)
            Math3D.quatToMatrix(baseRot[0], baseRot[1], baseRot[2], baseRot[3], rotMat)
            Matrix.multiplyMM(tmpA, 0, out, 0, rotMat, 0)
            System.arraycopy(tmpA, 0, out, 0, 16)
            if (extraRotX != 0f) Matrix.rotateM(out, 0, extraRotX, 1f, 0f, 0f)
            if (extraRotY != 0f) Matrix.rotateM(out, 0, extraRotY, 0f, 1f, 0f)
            if (extraRotZ != 0f) Matrix.rotateM(out, 0, extraRotZ, 0f, 0f, 1f)
            Matrix.scaleM(out, 0, baseScale[0] * dynamicScale, baseScale[1] * dynamicScale, baseScale[2] * dynamicScale)
            return out
        }
        if (extraOffsetX != 0f || extraOffsetY != 0f || extraOffsetZ != 0f) {
            Matrix.translateM(out, 0, extraOffsetX, extraOffsetY, extraOffsetZ)
        }
        if (extraRotX != 0f) Matrix.rotateM(out, 0, extraRotX, 1f, 0f, 0f)
        if (extraRotY != 0f) Matrix.rotateM(out, 0, extraRotY, 0f, 1f, 0f)
        if (extraRotZ != 0f) Matrix.rotateM(out, 0, extraRotZ, 0f, 0f, 1f)
        if (dynamicScale != 1f) {
            Matrix.scaleM(out, 0, dynamicScale, dynamicScale, dynamicScale)
        }
        return out
    }
}

object GlbLoader {
    private const val TAG = "GlbLoader"
    private const val MAGIC_GLTF = 0x46546C67
    private const val CHUNK_JSON = 0x4E4F534A
    private const val CHUNK_BIN = 0x004E4942

    fun loadFromAssets(context: Context, assetPath: String): GlbModel {
        val bytes = context.assets.open(assetPath).use { it.readBytes() }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        val magic = buf.int
        require(magic == MAGIC_GLTF) { "Invalid GLB magic in $assetPath" }
        val version = buf.int
        require(version == 2) { "Unsupported glTF version $version in $assetPath" }
        buf.int // total length

        var jsonStr = ""
        var binStart = 0
        var binLen = 0
        while (buf.hasRemaining()) {
            val chunkLen = buf.int
            val chunkType = buf.int
            val chunkDataStart = buf.position()
            when (chunkType) {
                CHUNK_JSON -> {
                    jsonStr = String(bytes, chunkDataStart, chunkLen, Charsets.UTF_8)
                }
                CHUNK_BIN -> {
                    binStart = chunkDataStart
                    binLen = chunkLen
                }
            }
            buf.position(chunkDataStart + chunkLen)
        }

        val rootJson = JSONObject(jsonStr)
        val bufferViews = rootJson.optJSONArray("bufferViews")
        val accessors = rootJson.optJSONArray("accessors")
        val materialsJson = rootJson.optJSONArray("materials")
        val texturesJson = rootJson.optJSONArray("textures")
        val imagesJson = rootJson.optJSONArray("images")
        val meshesJson = rootJson.optJSONArray("meshes")
        val nodesJson = rootJson.optJSONArray("nodes")
        val scenesJson = rootJson.optJSONArray("scenes")

        fun bvOffset(bvIdx: Int): Int {
            val bv = bufferViews.getJSONObject(bvIdx)
            return binStart + bv.optInt("byteOffset", 0)
        }
        fun bvLength(bvIdx: Int): Int {
            return bufferViews.getJSONObject(bvIdx).getInt("byteLength")
        }
        fun bvStride(bvIdx: Int): Int {
            return bufferViews.getJSONObject(bvIdx).optInt("byteStride", 0)
        }

        // Load embedded PNG textures
        val loadedTexIds = mutableListOf<Int>()
        val imageTexMap = mutableMapOf<Int, Int>()
        if (imagesJson != null) {
            for (i in 0 until imagesJson.length()) {
                val imgObj = imagesJson.getJSONObject(i)
                val bvIdx = imgObj.optInt("bufferView", -1)
                if (bvIdx >= 0) {
                    val off = bvOffset(bvIdx)
                    val len = bvLength(bvIdx)
                    val bmp = BitmapFactory.decodeByteArray(bytes, off, len)
                    if (bmp != null) {
                        val texArr = IntArray(1)
                        GLES30.glGenTextures(1, texArr, 0)
                        val tid = texArr[0]
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tid)
                        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR_MIPMAP_LINEAR)
                        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
                        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_REPEAT)
                        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_REPEAT)
                        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
                        GLES30.glGenerateMipmap(GLES30.GL_TEXTURE_2D)
                        bmp.recycle()
                        loadedTexIds.add(tid)
                        imageTexMap[i] = tid
                    }
                }
            }
        }

        fun texIdForGlTFTexture(texIdx: Int): Int {
            if (texIdx < 0 || texturesJson == null) return 0
            val src = texturesJson.getJSONObject(texIdx).optInt("source", -1)
            return imageTexMap[src] ?: 0
        }

        // Parse materials
        val materials = mutableListOf<GlbMaterial>()
        if (materialsJson != null) {
            for (i in 0 until materialsJson.length()) {
                val m = materialsJson.getJSONObject(i)
                val pbr = m.optJSONObject("pbrMetallicRoughness")
                val baseColor = floatArrayOf(0.85f, 0.85f, 0.85f, 1f)
                var metallic = 0f
                var roughness = 0.55f
                var texIdx = -1
                if (pbr != null) {
                    val bcf = pbr.optJSONArray("baseColorFactor")
                    if (bcf != null) {
                        for (k in 0..3) baseColor[k] = bcf.getDouble(k).toFloat()
                    }
                    metallic = pbr.optDouble("metallicFactor", 0.0).toFloat()
                    roughness = pbr.optDouble("roughnessFactor", 0.55).toFloat()
                    val bct = pbr.optJSONObject("baseColorTexture")
                    if (bct != null) texIdx = bct.optInt("index", -1)
                }
                val emArr = floatArrayOf(0f, 0f, 0f)
                val emJson = m.optJSONArray("emissiveFactor")
                var emStr = 0f
                if (emJson != null) {
                    for (k in 0..2) emArr[k] = emJson.getDouble(k).toFloat()
                    emStr = if (emArr[0] + emArr[1] + emArr[2] > 0.01f) 1.0f else 0f
                }
                val exts = m.optJSONObject("extensions")
                val emExt = exts?.optJSONObject("KHR_materials_emissive_strength")
                if (emExt != null) {
                    emStr = emExt.optDouble("emissiveStrength", emStr.toDouble()).toFloat()
                }
                materials.add(GlbMaterial(baseColor, metallic, roughness, emArr, emStr, texIdx))
            }
        }

        fun readFloats(accIdx: Int, numComponents: Int): FloatArray {
            val acc = accessors!!.getJSONObject(accIdx)
            val count = acc.getInt("count")
            val bvIdx = acc.getInt("bufferView")
            val accOff = acc.optInt("byteOffset", 0)
            val start = bvOffset(bvIdx) + accOff
            val stride = bvStride(bvIdx).let { if (it == 0) numComponents * 4 else it }
            val out = FloatArray(count * numComponents)
            // ByteBuffer.wrap(bytes, off, len).getFloat(idx) still indexes from 0, NOT off!
            // Always index from the start of the full backing array using absolute `start`.
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val binEnd = binStart + binLen
            for (i in 0 until count) {
                val base = start + i * stride
                check(base >= binStart && base + numComponents * 4 <= binEnd) {
                    "GLB float read out of BIN bounds in $assetPath: base=$base, bin=[$binStart,$binEnd)"
                }
                for (c in 0 until numComponents) {
                    out[i * numComponents + c] = bb.getFloat(base + c * 4)
                }
            }
            return out
        }

        fun buildPrimitive(primJson: JSONObject): GlbPrimitive {
            val attrs = primJson.getJSONObject("attributes")
            val pos = readFloats(attrs.getInt("POSITION"), 3)
            val vertCount = pos.size / 3
            val nrm = if (attrs.has("NORMAL")) readFloats(attrs.getInt("NORMAL"), 3)
            else FloatArray(vertCount * 3).also { for (i in 0 until vertCount) it[i * 3 + 1] = 1f }
            val uv = if (attrs.has("TEXCOORD_0")) readFloats(attrs.getInt("TEXCOORD_0"), 2)
            else FloatArray(vertCount * 2)

            val vaoArr = IntArray(1)
            GLES30.glGenVertexArrays(1, vaoArr, 0)
            val vao = vaoArr[0]
            GLES30.glBindVertexArray(vao)

            val vbos = mutableListOf<Int>()
            fun uploadFloatAttr(loc: Int, data: FloatArray, size: Int) {
                val idArr = IntArray(1)
                GLES30.glGenBuffers(1, idArr, 0)
                val vbo = idArr[0]
                vbos.add(vbo)
                val fb: FloatBuffer = ByteBuffer.allocateDirect(data.size * 4)
                    .order(ByteOrder.nativeOrder()).asFloatBuffer().put(data)
                fb.position(0)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, vbo)
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, data.size * 4, fb, GLES30.GL_STATIC_DRAW)
                GLES30.glEnableVertexAttribArray(loc)
                GLES30.glVertexAttribPointer(loc, size, GLES30.GL_FLOAT, false, 0, 0)
            }
            uploadFloatAttr(0, pos, 3)
            uploadFloatAttr(1, nrm, 3)
            uploadFloatAttr(2, uv, 2)

            var indexed = false
            var indexType = GLES30.GL_UNSIGNED_SHORT
            var drawCount = vertCount

            if (primJson.has("indices")) {
                indexed = true
                val acc = accessors.getJSONObject(primJson.getInt("indices"))
                val count = acc.getInt("count")
                val compType = acc.getInt("componentType") // 5121=UBYTE, 5123=USHORT, 5125=UINT
                val bvIdx = acc.getInt("bufferView")
                val accOff = acc.optInt("byteOffset", 0)
                val start = bvOffset(bvIdx) + accOff
                val idArr = IntArray(1)
                GLES30.glGenBuffers(1, idArr, 0)
                val ebo = idArr[0]
                vbos.add(ebo)
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, ebo)
                drawCount = count
                when (compType) {
                    5121 -> {
                        // Convert UBYTE to USHORT for broad ES3 consistency
                        indexType = GLES30.GL_UNSIGNED_SHORT
                        val sb: ShortBuffer = ByteBuffer.allocateDirect(count * 2)
                            .order(ByteOrder.nativeOrder()).asShortBuffer()
                        for (i in 0 until count) sb.put((bytes[start + i].toInt() and 0xFF).toShort())
                        sb.position(0)
                        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, count * 2, sb, GLES30.GL_STATIC_DRAW)
                    }
                    5123 -> {
                        indexType = GLES30.GL_UNSIGNED_SHORT
                        val bb = ByteBuffer.allocateDirect(count * 2).order(ByteOrder.nativeOrder())
                        bb.put(bytes, start, count * 2)
                        bb.position(0)
                        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, count * 2, bb, GLES30.GL_STATIC_DRAW)
                    }
                    5125 -> {
                        indexType = GLES30.GL_UNSIGNED_INT
                        val bb = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder())
                        bb.put(bytes, start, count * 4)
                        bb.position(0)
                        GLES30.glBufferData(GLES30.GL_ELEMENT_ARRAY_BUFFER, count * 4, bb, GLES30.GL_STATIC_DRAW)
                    }
                }
            }

            GLES30.glBindVertexArray(0)
            val matIdx = primJson.optInt("material", -1)
            val mat = if (matIdx in materials.indices) materials[matIdx] else GlbMaterial()
            val tid = texIdForGlTFTexture(mat.textureIndex)
            return GlbPrimitive(vao, vbos.toIntArray(), drawCount, indexed, indexType, mat, tid)
        }

        val meshes = mutableListOf<GlbMesh>()
        if (meshesJson != null) {
            for (i in 0 until meshesJson.length()) {
                val primsJson = meshesJson.getJSONObject(i).getJSONArray("primitives")
                val prims = mutableListOf<GlbPrimitive>()
                for (p in 0 until primsJson.length()) {
                    prims.add(buildPrimitive(primsJson.getJSONObject(p)))
                }
                meshes.add(GlbMesh(prims))
            }
        }

        val nodes = mutableListOf<GlbNode>()
        val nodeByName = mutableMapOf<String, GlbNode>()
        if (nodesJson != null) {
            for (i in 0 until nodesJson.length()) {
                val nj = nodesJson.getJSONObject(i)
                val name = nj.optString("name", "node_$i")
                val hasMatrix = nj.has("matrix")
                val baseMatrix = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
                val basePos = floatArrayOf(0f, 0f, 0f)
                val baseRot = floatArrayOf(0f, 0f, 0f, 1f)
                val baseScale = floatArrayOf(1f, 1f, 1f)
                if (hasMatrix) {
                    val ma = nj.getJSONArray("matrix")
                    for (k in 0..15) baseMatrix[k] = ma.getDouble(k).toFloat()
                } else {
                    nj.optJSONArray("translation")?.let {
                        for (k in 0..2) basePos[k] = it.getDouble(k).toFloat()
                    }
                    nj.optJSONArray("rotation")?.let {
                        for (k in 0..3) baseRot[k] = it.getDouble(k).toFloat()
                    }
                    nj.optJSONArray("scale")?.let {
                        for (k in 0..2) baseScale[k] = it.getDouble(k).toFloat()
                    }
                }
                val meshIdx = nj.optInt("mesh", -1)
                val mesh = if (meshIdx in meshes.indices) meshes[meshIdx] else null
                val node = GlbNode(name, baseMatrix, basePos, baseRot, baseScale, hasMatrix, mesh)
                nodes.add(node)
                nodeByName[name] = node
            }
            for (i in 0 until nodesJson.length()) {
                val children = nodesJson.getJSONObject(i).optJSONArray("children")
                if (children != null) {
                    for (c in 0 until children.length()) {
                        nodes[i].children.add(nodes[children.getInt(c)])
                    }
                }
            }
        }

        val rootNodes = mutableListOf<GlbNode>()
        val sceneIdx = rootJson.optInt("scene", 0)
        if (scenesJson != null && sceneIdx < scenesJson.length()) {
            val sNodes = scenesJson.getJSONObject(sceneIdx).optJSONArray("nodes")
            if (sNodes != null) {
                for (i in 0 until sNodes.length()) rootNodes.add(nodes[sNodes.getInt(i)])
            }
        } else if (nodes.isNotEmpty()) {
            rootNodes.add(nodes[0])
        }

        Log.i(TAG, "Loaded GLB $assetPath: ${nodes.size} nodes, ${meshes.size} meshes, ${loadedTexIds.size} textures")
        return GlbModel(assetPath, nodes, rootNodes, nodeByName, loadedTexIds)
    }
}
