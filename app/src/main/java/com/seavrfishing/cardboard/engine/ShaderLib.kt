package com.seavrfishing.cardboard.engine

import android.opengl.GLES30
import android.util.Log

private const val SHADER_TAG = "ShaderLib"

fun compileShaderProgram(vertSrc: String, fragSrc: String, label: String): Int {
    fun compile(type: Int, src: String): Int {
        val sh = GLES30.glCreateShader(type)
        GLES30.glShaderSource(sh, src)
        GLES30.glCompileShader(sh)
        val ok = IntArray(1)
        GLES30.glGetShaderiv(sh, GLES30.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] == 0) {
            val info = GLES30.glGetShaderInfoLog(sh)
            Log.e(SHADER_TAG, "Compile error in $label (${if (type == GLES30.GL_VERTEX_SHADER) "VS" else "FS"}): $info")
            throw RuntimeException("Shader compile failed ($label): $info")
        }
        return sh
    }
    val vs = compile(GLES30.GL_VERTEX_SHADER, vertSrc)
    val fs = compile(GLES30.GL_FRAGMENT_SHADER, fragSrc)
    val prog = GLES30.glCreateProgram()
    GLES30.glAttachShader(prog, vs)
    GLES30.glAttachShader(prog, fs)
    GLES30.glLinkProgram(prog)
    val ok = IntArray(1)
    GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, ok, 0)
    if (ok[0] == 0) {
        val info = GLES30.glGetProgramInfoLog(prog)
        Log.e(SHADER_TAG, "Link error in $label: $info")
        throw RuntimeException("Shader link failed ($label): $info")
    }
    GLES30.glDeleteShader(vs)
    GLES30.glDeleteShader(fs)
    return prog
}

/**
 * Lit PBR-inspired shader for Blender GLB models:
 *  - Sun directional + specular GGX approximation + sky/sea hemisphere ambient
 *  - Warm pier lantern point light
 *  - Dynamic cantilever fishing-rod bend vertex deformation
 *  - Atmospheric coastal horizon fog + ACES filmic tone mapping
 */
class LitMeshShader {
    val program = compileShaderProgram(VS, FS, "LitMesh")
    private val uMvp = GLES30.glGetUniformLocation(program, "uVP")
    private val uModel = GLES30.glGetUniformLocation(program, "uModel")
    private val uCamPos = GLES30.glGetUniformLocation(program, "uCamPos")
    private val uSunDir = GLES30.glGetUniformLocation(program, "uSunDir")
    private val uSunColor = GLES30.glGetUniformLocation(program, "uSunColor")
    private val uSkyColor = GLES30.glGetUniformLocation(program, "uSkyColor")
    private val uFogColor = GLES30.glGetUniformLocation(program, "uFogColor")
    private val uFogDensity = GLES30.glGetUniformLocation(program, "uFogDensity")
    private val uLanternPos = GLES30.glGetUniformLocation(program, "uLanternPos")
    private val uBaseColor = GLES30.glGetUniformLocation(program, "uBaseColor")
    private val uMetallic = GLES30.glGetUniformLocation(program, "uMetallic")
    private val uRoughness = GLES30.glGetUniformLocation(program, "uRoughness")
    private val uEmission = GLES30.glGetUniformLocation(program, "uEmission")
    private val uHasTex = GLES30.glGetUniformLocation(program, "uHasTex")
    private val uTex = GLES30.glGetUniformLocation(program, "uTex")
    private val uRodBendEnabled = GLES30.glGetUniformLocation(program, "uRodBendEnabled")
    private val uRodBendVec = GLES30.glGetUniformLocation(program, "uRodBendVec")
    private val uFishSwimAmp = GLES30.glGetUniformLocation(program, "uFishSwimAmp")
    private val uTime = GLES30.glGetUniformLocation(program, "uTime")

    private var bendEnabledVal = 0f

    fun use(
        vp: FloatArray, camPos: Vec3, sunDir: Vec3, sunColor: Vec3,
        skyColor: Vec3, fogColor: Vec3, fogDensity: Float, time: Float
    ) {
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMvp, 1, false, vp, 0)
        GLES30.glUniform3f(uCamPos, camPos.x, camPos.y, camPos.z)
        GLES30.glUniform3f(uSunDir, sunDir.x, sunDir.y, sunDir.z)
        GLES30.glUniform3f(uSunColor, sunColor.x, sunColor.y, sunColor.z)
        GLES30.glUniform3f(uSkyColor, skyColor.x, skyColor.y, skyColor.z)
        GLES30.glUniform3f(uFogColor, fogColor.x, fogColor.y, fogColor.z)
        GLES30.glUniform1f(uFogDensity, fogDensity)
        GLES30.glUniform3f(uLanternPos, 1.42f, 1.44f, -1.56f)
        GLES30.glUniform1f(uTime, time)
        GLES30.glUniform1f(uFishSwimAmp, 0f)
        GLES30.glUniform2f(uRodBendVec, 0f, 0f)
        GLES30.glUniform1f(uRodBendEnabled, 0f)
        GLES30.glUniform1i(uTex, 0)
    }

    fun setModelMatrix(model: FloatArray) {
        GLES30.glUniformMatrix4fv(uModel, 1, false, model, 0)
    }

    fun setRodBendAmount(bendDown: Float, bendSide: Float) {
        GLES30.glUniform2f(uRodBendVec, bendSide, bendDown)
    }

    fun setRodBend(enabled: Float) {
        bendEnabledVal = enabled
        GLES30.glUniform1f(uRodBendEnabled, enabled)
    }

    fun setFishSwim(amp: Float) {
        GLES30.glUniform1f(uFishSwimAmp, amp)
    }

    fun bindMaterial(mat: GlbMaterial, textureId: Int) {
        GLES30.glUniform4f(uBaseColor, mat.baseColor[0], mat.baseColor[1], mat.baseColor[2], mat.baseColor[3])
        GLES30.glUniform1f(uMetallic, mat.metallic)
        GLES30.glUniform1f(uRoughness, mat.roughness)
        GLES30.glUniform3f(
            uEmission,
            mat.emission[0] * mat.emissionStrength,
            mat.emission[1] * mat.emissionStrength,
            mat.emission[2] * mat.emissionStrength
        )
        if (textureId != 0) {
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
            GLES30.glUniform1i(uHasTex, 1)
        } else {
            GLES30.glUniform1i(uHasTex, 0)
        }
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUv;

uniform mat4 uVP;
uniform mat4 uModel;
uniform float uRodBendEnabled;
uniform vec2 uRodBendVec;
uniform float uFishSwimAmp;
uniform float uTime;

out vec3 vWorldPos;
out vec3 vNormal;
out vec2 vUv;

void main() {
    vec3 pos = aPos;
    vec3 nrm = aNormal;

    // Cantilever flexible fishing rod bending along OpenGL -Z (Blender +Y)
    if (uRodBendEnabled > 0.5) {
        float dist = max(0.0, (-pos.z) - 0.34);
        float t = clamp(dist / 2.26, 0.0, 1.0);
        float flex = t * t;
        pos.y -= uRodBendVec.y * flex;
        pos.x += uRodBendVec.x * flex;
        // Slight foreshortening so rod arc feels physical
        pos.z += 0.22 * (uRodBendVec.y * uRodBendVec.y + uRodBendVec.x * uRodBendVec.x) * flex;
    }

    // Smooth swimming S-wave undulation along fish spine (nose at -Z, tail at +Z)
    if (uFishSwimAmp > 0.001) {
        float spine = clamp((pos.z + 0.55) / 1.1, 0.0, 1.0);
        float wave = sin(uTime * 8.5 - pos.z * 5.2) * spine * spine * uFishSwimAmp;
        pos.x += wave;
    }

    vec4 wp = uModel * vec4(pos, 1.0);
    vWorldPos = wp.xyz;
    vec3 mn = mat3(uModel) * nrm;
    vNormal = length(mn) > 1e-5 ? normalize(mn) : vec3(0.0, 1.0, 0.0);
    vUv = aUv;
    gl_Position = uVP * wp;
}
"""

        private const val FS = """#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in vec2 vUv;

uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform float uFogDensity;
uniform vec3 uLanternPos;

uniform vec4 uBaseColor;
uniform float uMetallic;
uniform float uRoughness;
uniform vec3 uEmission;
uniform int uHasTex;
uniform sampler2D uTex;

out vec4 fragColor;

vec3 acesToneMap(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    vec3 albedo = uBaseColor.rgb;
    if (uHasTex == 1) {
        albedo *= texture(uTex, vUv).rgb;
    }
    vec3 N = length(vNormal) > 1e-5 ? normalize(vNormal) : vec3(0.0, 1.0, 0.0);
    vec3 toCam = uCamPos - vWorldPos;
    vec3 V = length(toCam) > 1e-5 ? normalize(toCam) : vec3(0.0, 0.0, 1.0);
    if (!gl_FrontFacing) N = -N;

    vec3 L = normalize(uSunDir);
    vec3 H = normalize(L + V);

    float ndl = max(dot(N, L), 0.0);
    float ndv = max(dot(N, V), 0.001);
    float ndh = max(dot(N, H), 0.0);

    // Specular & Fresnel approximation
    float shininess = mix(128.0, 10.0, clamp(uRoughness, 0.0, 1.0));
    float specPow = pow(ndh, shininess) * mix(0.25, 1.25, uMetallic);
    vec3 F0 = mix(vec3(0.04), albedo, uMetallic);
    vec3 fresnel = F0 + (1.0 - F0) * pow(1.0 - ndv, 4.0);

    vec3 diffuse = albedo * (1.0 - uMetallic * 0.68) * ndl * uSunColor;
    vec3 specular = mix(vec3(1.0), albedo, uMetallic) * specPow * uSunColor * (1.3 - uRoughness * 0.8);

    // Sky / Ocean bounce hemisphere ambient
    float hemi = N.y * 0.5 + 0.5;
    vec3 seaBounce = vec3(0.11, 0.30, 0.38);
    vec3 ambient = albedo * mix(seaBounce, uSkyColor * 0.72, hemi) * 0.78;

    // Warm pier lantern point light
    vec3 toLantern = uLanternPos - vWorldPos;
    float d2 = dot(toLantern, toLantern);
    float atten = 1.0 / (1.0 + 0.16 * d2);
    vec3 lDir = d2 > 1e-6 ? normalize(toLantern) : vec3(0.0, 1.0, 0.0);
    float lDiff = max(dot(N, lDir), 0.0);
    vec3 lanternLight = vec3(1.0, 0.72, 0.32) * lDiff * atten * 1.65 * albedo;

    // Subtle rim glow for VR silhouette clarity
    vec3 rim = uSkyColor * fresnel * 0.30;

    vec3 color = ambient + diffuse + specular + lanternLight + rim + uEmission;

    // Exponential coastal atmospheric fog
    float dist = length(vWorldPos - uCamPos);
    float fog = 1.0 - exp(-pow(dist * uFogDensity, 1.45));
    color = mix(color, uFogColor, clamp(fog, 0.0, 1.0));

    color = acesToneMap(color);
    fragColor = vec4(color, uBaseColor.a);
}
"""
    }
}

/**
 * Animated Gerstner ocean water shader with crest whitecaps, sky reflection,
 * sun glitter path, and expanding circular ripples around bobber & splashing fish.
 */
class OceanShader {
    val program = compileShaderProgram(VS, FS, "Ocean")
    private val uVP = GLES30.glGetUniformLocation(program, "uVP")
    private val uTime = GLES30.glGetUniformLocation(program, "uTime")
    private val uCamPos = GLES30.glGetUniformLocation(program, "uCamPos")
    private val uSunDir = GLES30.glGetUniformLocation(program, "uSunDir")
    private val uSunColor = GLES30.glGetUniformLocation(program, "uSunColor")
    private val uSkyColor = GLES30.glGetUniformLocation(program, "uSkyColor")
    private val uFogColor = GLES30.glGetUniformLocation(program, "uFogColor")
    private val uRipplePos = GLES30.glGetUniformLocation(program, "uRipplePos")
    private val uRippleAmp = GLES30.glGetUniformLocation(program, "uRippleAmp")
    private val uDeepColor = GLES30.glGetUniformLocation(program, "uDeepColor")
    private val uShallowColor = GLES30.glGetUniformLocation(program, "uShallowColor")

    fun use(
        vp: FloatArray, time: Float, camPos: Vec3, sunDir: Vec3, sunColor: Vec3,
        skyColor: Vec3, fogColor: Vec3, deepColor: Vec3, shallowColor: Vec3,
        ripplePos: Vec3, rippleAmp: Float
    ) {
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uVP, 1, false, vp, 0)
        GLES30.glUniform1f(uTime, time)
        GLES30.glUniform3f(uCamPos, camPos.x, camPos.y, camPos.z)
        GLES30.glUniform3f(uSunDir, sunDir.x, sunDir.y, sunDir.z)
        GLES30.glUniform3f(uSunColor, sunColor.x, sunColor.y, sunColor.z)
        GLES30.glUniform3f(uSkyColor, skyColor.x, skyColor.y, skyColor.z)
        GLES30.glUniform3f(uFogColor, fogColor.x, fogColor.y, fogColor.z)
        GLES30.glUniform3f(uDeepColor, deepColor.x, deepColor.y, deepColor.z)
        GLES30.glUniform3f(uShallowColor, shallowColor.x, shallowColor.y, shallowColor.z)
        GLES30.glUniform3f(uRipplePos, ripplePos.x, ripplePos.y, ripplePos.z)
        GLES30.glUniform1f(uRippleAmp, rippleAmp)
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;

uniform mat4 uVP;
uniform float uTime;
uniform vec3 uRipplePos;
uniform float uRippleAmp;

out vec3 vWorldPos;
out float vWaveH;
out float vRipple;

float waveHeight(vec2 p, float t) {
    float h = 0.0;
    h += sin(p.x * 0.19 + p.y * 0.11 + t * 1.15) * 0.16;
    h += sin(p.x * -0.14 + p.y * 0.27 + t * 1.48) * 0.11;
    h += sin(p.x * 0.37 - p.y * 0.21 + t * 2.05) * 0.055;
    h += sin(p.x * -0.07 - p.y * 0.09 + t * 0.72) * 0.22;
    h += cos(p.x * 0.58 + p.y * 0.43 + t * 2.65) * 0.028;
    return h;
}

void main() {
    vec3 p = aPos;
    float h = waveHeight(p.xz, uTime);
    float dRip = length(p.xz - uRipplePos.xz);
    float rip = sin(dRip * 4.5 - uTime * 9.0) * exp(-dRip * 0.38) * uRippleAmp;
    p.y = -0.85 + h + rip * 0.14;
    vWorldPos = p;
    vWaveH = h;
    vRipple = rip;
    gl_Position = uVP * vec4(p, 1.0);
}
"""

        private const val FS = """#version 300 es
precision highp float;
in vec3 vWorldPos;
in float vWaveH;
in float vRipple;

uniform float uTime;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uSkyColor;
uniform vec3 uFogColor;
uniform vec3 uDeepColor;
uniform vec3 uShallowColor;
uniform vec3 uRipplePos;
uniform float uRippleAmp;

out vec4 fragColor;

float waveHeight(vec2 p, float t) {
    float h = 0.0;
    h += sin(p.x * 0.19 + p.y * 0.11 + t * 1.15) * 0.16;
    h += sin(p.x * -0.14 + p.y * 0.27 + t * 1.48) * 0.11;
    h += sin(p.x * 0.37 - p.y * 0.21 + t * 2.05) * 0.055;
    h += sin(p.x * -0.07 - p.y * 0.09 + t * 0.72) * 0.22;
    h += cos(p.x * 0.58 + p.y * 0.43 + t * 2.65) * 0.028;
    // Fine sparkling micro-ripples
    h += sin(p.x * 1.7 + p.y * 1.3 + t * 3.4) * 0.012;
    h += cos(p.x * -2.1 + p.y * 1.9 + t * 2.9) * 0.010;
    return h;
}

void main() {
    float eps = 0.22;
    vec2 xz = vWorldPos.xz;
    float h0 = waveHeight(xz, uTime);
    float hx = waveHeight(xz + vec2(eps, 0.0), uTime);
    float hz = waveHeight(xz + vec2(0.0, eps), uTime);
    vec3 N = normalize(vec3(h0 - hx, eps, h0 - hz));

    vec3 V = normalize(uCamPos - vWorldPos);
    vec3 L = normalize(uSunDir);
    vec3 H = normalize(L + V);

    float ndv = max(dot(N, V), 0.0);
    float fresnel = pow(1.0 - ndv, 3.6);

    // Rich subsurface scattering on wave crests
    float crest = smoothstep(-0.08, 0.42, vWaveH);
    vec3 waterCol = mix(uDeepColor, uShallowColor, crest * 0.72 + clamp(1.0 - length(xz) / 48.0, 0.0, 0.35));

    // Sky reflection
    vec3 R = reflect(-V, N);
    vec3 reflSky = mix(uFogColor, uSkyColor * 1.25, clamp(R.y * 1.8 + 0.1, 0.0, 1.0));
    vec3 color = mix(waterCol, reflSky, clamp(fresnel * 0.85 + 0.08, 0.0, 0.90));

    // Dramatic sun glitter path across ocean
    float specBroad = pow(max(dot(N, H), 0.0), 42.0) * 0.75;
    float specSharp = pow(max(dot(N, H), 0.0), 280.0) * 2.6;
    color += uSunColor * (specBroad + specSharp);

    // Subtle animated foam crests + expanding bobber ring foam
    float foam = smoothstep(0.31, 0.48, vWaveH + sin(xz.x * 0.8 + uTime * 1.5) * 0.05);
    float dRip = length(xz - uRipplePos.xz);
    float ringFoam = smoothstep(0.28, 0.75, abs(sin(dRip * 4.5 - uTime * 9.0))) * exp(-dRip * 0.45) * uRippleAmp * 0.85;
    color = mix(color, vec3(0.92, 0.96, 1.0), clamp(foam * 0.65 + ringFoam, 0.0, 0.88));

    // Distant horizon blend
    float dist = length(vWorldPos - uCamPos);
    float fog = 1.0 - exp(-pow(dist * 0.0085, 1.65));
    color = mix(color, uFogColor, clamp(fog, 0.0, 1.0));

    // Subtle warmth from pier lantern onto nearby water
    vec3 toLantern = vec3(1.42, 1.44, -1.56) - vWorldPos;
    float ld = dot(toLantern, toLantern);
    color += vec3(1.0, 0.66, 0.25) * (0.45 / (1.0 + 0.08 * ld));

    color = clamp((color * (2.51 * color + 0.03)) / (color * (2.43 * color + 0.59) + 0.14), 0.0, 1.0);
    fragColor = vec4(color, 1.0);
}
"""
    }
}

/**
 * Atmospheric coastal sky dome with glowing sun corona and soft drifting clouds.
 */
class SkyShader {
    val program = compileShaderProgram(VS, FS, "Sky")
    private val uVP = GLES30.glGetUniformLocation(program, "uVP")
    private val uSunDir = GLES30.glGetUniformLocation(program, "uSunDir")
    private val uSunColor = GLES30.glGetUniformLocation(program, "uSunColor")
    private val uZenith = GLES30.glGetUniformLocation(program, "uZenith")
    private val uHorizon = GLES30.glGetUniformLocation(program, "uHorizon")
    private val uTime = GLES30.glGetUniformLocation(program, "uTime")

    fun use(vp: FloatArray, sunDir: Vec3, sunColor: Vec3, zenith: Vec3, horizon: Vec3, time: Float) {
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uVP, 1, false, vp, 0)
        GLES30.glUniform3f(uSunDir, sunDir.x, sunDir.y, sunDir.z)
        GLES30.glUniform3f(uSunColor, sunColor.x, sunColor.y, sunColor.z)
        GLES30.glUniform3f(uZenith, zenith.x, zenith.y, zenith.z)
        GLES30.glUniform3f(uHorizon, horizon.x, horizon.y, horizon.z)
        GLES30.glUniform1f(uTime, time)
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
out vec3 vDir;
void main() {
    vDir = aPos;
    vec4 pos = uVP * vec4(aPos * 280.0, 1.0);
    gl_Position = pos.xyww;
}
"""

        private const val FS = """#version 300 es
precision highp float;
in vec3 vDir;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uZenith;
uniform vec3 uHorizon;
uniform float uTime;
out vec4 fragColor;

float hash2(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}
float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = hash2(i);
    float b = hash2(i + vec2(1.0, 0.0));
    float c = hash2(i + vec2(0.0, 1.0));
    float d = hash2(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; i++) {
        v += a * vnoise(p);
        p *= 2.05;
        a *= 0.5;
    }
    return v;
}

void main() {
    vec3 dir = normalize(vDir);
    float h = clamp(dir.y, 0.0, 1.0);
    vec3 sky = mix(uHorizon, uZenith, pow(h, 0.52));

    // Glowing solar Mie halo & disc
    float sd = max(dot(dir, normalize(uSunDir)), 0.0);
    sky += uSunColor * pow(sd, 9.0) * 0.42;
    sky += uSunColor * pow(sd, 120.0) * 0.95;
    sky += vec3(1.0, 0.98, 0.90) * smoothstep(0.9980, 0.9994, sd) * 2.4;

    // Soft coastal cumulus clouds drifting lazily
    if (dir.y > 0.03) {
        vec2 cp = dir.xz / (dir.y + 0.22) * 1.45 + vec2(uTime * 0.008, uTime * 0.003);
        float c = fbm(cp);
        float cloudMask = smoothstep(0.47, 0.78, c) * smoothstep(0.03, 0.22, dir.y);
        vec3 cloudLit = mix(vec3(0.92, 0.94, 0.98), uSunColor * 1.25, 0.45 + 0.5 * pow(sd, 3.0));
        sky = mix(sky, cloudLit, cloudMask * 0.76);
    }

    fragColor = vec4(sky, 1.0);
}
"""
    }
}

/**
 * Simple unlit line/particle shader for fishing line, splash droplets, and hand skeleton viz.
 */
class SimpleColorShader {
    val program = compileShaderProgram(VS, FS, "SimpleColor")
    private val uVP = GLES30.glGetUniformLocation(program, "uVP")
    private val uColor = GLES30.glGetUniformLocation(program, "uColor")

    fun use(vp: FloatArray, r: Float, g: Float, b: Float, a: Float) {
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uVP, 1, false, vp, 0)
        GLES30.glUniform4f(uColor, r, g, b, a)
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
void main() {
    gl_Position = uVP * vec4(aPos, 1.0);
    gl_PointSize = 7.0;
}
"""
        private const val FS = """#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }
"""
    }
}

/**
 * Textured quad shader for in-VR stereo HUD overlays (diegetic Russian text cards,
 * reticle, catch banner, tension bar).
 */
class HudQuadShader {
    val program = compileShaderProgram(VS, FS, "HudQuad")
    private val uMVP = GLES30.glGetUniformLocation(program, "uMVP")
    private val uAlpha = GLES30.glGetUniformLocation(program, "uAlpha")
    private val uTex = GLES30.glGetUniformLocation(program, "uTex")

    fun use(mvp: FloatArray, texId: Int, alpha: Float = 1f) {
        GLES30.glUseProgram(program)
        GLES30.glUniformMatrix4fv(uMVP, 1, false, mvp, 0)
        GLES30.glUniform1f(uAlpha, alpha)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glUniform1i(uTex, 0)
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec2 aUv;
uniform mat4 uMVP;
out vec2 vUv;
void main() {
    vUv = aUv;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""
        private const val FS = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform float uAlpha;
out vec4 fragColor;
void main() {
    vec4 c = texture(uTex, vUv);
    if (c.a * uAlpha < 0.01) discard;
    fragColor = vec4(c.rgb, c.a * uAlpha);
}
"""
    }
}

/**
 * Authentic Google Cardboard radial barrel lens distortion + subtle chromatic aberration
 * + rounded lens vignette mask + crisp center eye divider.
 */
class CardboardDistortionShader {
    val program = compileShaderProgram(VS, FS, "CardboardDistortion")
    private val uTex = GLES30.glGetUniformLocation(program, "uTex")
    private val uK = GLES30.glGetUniformLocation(program, "uK")
    private val uStereo = GLES30.glGetUniformLocation(program, "uStereo")

    fun use(texId: Int, stereoMode: Boolean, k1: Float = 0.24f, k2: Float = 0.14f) {
        GLES30.glUseProgram(program)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glUniform1i(uTex, 0)
        GLES30.glUniform2f(uK, k1, k2)
        GLES30.glUniform1i(uStereo, if (stereoMode) 1 else 0)
    }

    companion object {
        private const val VS = """#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
}
"""
        private const val FS = """#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uK;
uniform int uStereo;
out vec4 fragColor;

void main() {
    if (uStereo == 0) {
        fragColor = texture(uTex, vUv);
        return;
    }

    // Center divider line for Cardboard alignment
    if (abs(vUv.x - 0.5) < 0.0028) {
        fragColor = vec4(0.18, 0.22, 0.28, 1.0);
        return;
    }

    bool isRight = vUv.x >= 0.5;
    vec2 eyeUv = vec2(isRight ? (vUv.x - 0.5) * 2.0 : vUv.x * 2.0, vUv.y);
    // Slight inward lens shift matching Cardboard optics
    vec2 p = (eyeUv - 0.5) * 2.0;
    float r2 = dot(p, p);
    float distScale = 1.0 + uK.x * r2 + uK.y * r2 * r2;
    vec2 dR = p * (distScale * 1.005);
    vec2 dG = p * distScale;
    vec2 dB = p * (distScale * 0.995);

    vec2 uvG = dG * 0.5 + 0.5;
    if (uvG.x < 0.0 || uvG.x > 1.0 || uvG.y < 0.0 || uvG.y > 1.0) {
        fragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float baseOff = isRight ? 0.5 : 0.0;
    vec2 sR = vec2(baseOff + clamp(dR.x * 0.5 + 0.5, 0.0, 1.0) * 0.5, clamp(dR.y * 0.5 + 0.5, 0.0, 1.0));
    vec2 sG = vec2(baseOff + uvG.x * 0.5, uvG.y);
    vec2 sB = vec2(baseOff + clamp(dB.x * 0.5 + 0.5, 0.0, 1.0) * 0.5, clamp(dB.y * 0.5 + 0.5, 0.0, 1.0));

    vec3 col = vec3(texture(uTex, sR).r, texture(uTex, sG).g, texture(uTex, sB).b);
    float vig = smoothstep(1.38, 0.95, length(p));
    fragColor = vec4(col * vig, 1.0);
}
"""
    }
}
