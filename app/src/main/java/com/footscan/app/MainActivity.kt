package com.footscan.app

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.view.Gravity
import android.view.Surface
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import com.google.ar.core.exceptions.UnavailableException
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.Locale
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

class MainActivity : Activity(), GLSurfaceView.Renderer {

    private lateinit var glSurfaceView: GLSurfaceView
    private lateinit var statusText: TextView

    private val sessionLock = Any()
    private var session: Session? = null
    private var textureSetForSession: Session? = null

    private var installRequested = false
    private var permissionRequested = false
    private var depthUnsupported = false

    private var cameraTextureId = -1
    private var shaderProgram = 0
    private var positionAttrib = 0
    private var texCoordAttrib = 0
    private var textureUniform = 0
    private var texCoordsInitialized = false

    private var viewportWidth = 0
    private var viewportHeight = 0
    private var viewportChanged = true
    private var lastDisplayRotation = -1
    private var lastUiUpdateMs = 0L

    private val patchSamples = ArrayList<Int>(25)

    private val quadCoords: FloatBuffer = ByteBuffer
        .allocateDirect(QUAD_COORDS.size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
        .apply {
            put(QUAD_COORDS)
            position(0)
        }

    private val quadTexCoords: FloatBuffer = ByteBuffer
        .allocateDirect(QUAD_COORDS.size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        glSurfaceView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(this@MainActivity)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }

        val density = resources.displayMetrics.density
        val padH = (14 * density).toInt()
        val padV = (10 * density).toInt()
        val margin = (14 * density).toInt()
        val topMargin = (56 * density).toInt()

        statusText = TextView(this).apply {
            text = "FootScan Raw Depth Check\nStarting camera..."
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.argb(175, 0, 0, 0))
            textSize = 14f
            typeface = Typeface.MONOSPACE
            setPadding(padH, padV, padH, padV)
        }

        val root = FrameLayout(this).apply {
            addView(
                glSurfaceView,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            )
            addView(
                statusText,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    gravity = Gravity.TOP or Gravity.START
                    setMargins(margin, topMargin, margin, margin)
                }
            )
        }

        setContentView(root)
    }

    override fun onResume() {
        super.onResume()

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            if (!permissionRequested) {
                permissionRequested = true
                requestPermissions(arrayOf(Manifest.permission.CAMERA), CAMERA_PERMISSION_CODE)
            } else {
                updateStatus("Camera permission denied.\nEnable Camera access in Settings.")
            }
            return
        }

        if (depthUnsupported) {
            updateStatus("ARCore Raw Depth API is not supported on this device.")
            return
        }

        try {
            if (session == null) {
                val installStatus = ArCoreApk.getInstance().requestInstall(this, !installRequested)
                if (installStatus == ArCoreApk.InstallStatus.INSTALL_REQUESTED) {
                    installRequested = true
                    return
                }

                val newSession = Session(this)
                if (!newSession.isDepthModeSupported(Config.DepthMode.RAW_DEPTH_ONLY)) {
                    newSession.close()
                    depthUnsupported = true
                    updateStatus("ARCore Raw Depth API is not supported on this device.")
                    return
                }

                val config = Config(newSession).apply {
                    depthMode = Config.DepthMode.RAW_DEPTH_ONLY
                    focusMode = Config.FocusMode.AUTO
                    updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
                }
                newSession.configure(config)

                synchronized(sessionLock) {
                    session = newSession
                    textureSetForSession = null
                    texCoordsInitialized = false
                }
            }

            synchronized(sessionLock) {
                session?.resume()
            }
            glSurfaceView.onResume()
        } catch (e: UnavailableException) {
            updateStatus("ARCore unavailable:\n${e.message ?: e.javaClass.simpleName}")
        } catch (e: CameraNotAvailableException) {
            synchronized(sessionLock) {
                session?.close()
                session = null
                textureSetForSession = null
            }
            updateStatus("Camera not available. Close other camera apps and reopen.")
        } catch (e: Exception) {
            updateStatus("Startup error:\n${e.message ?: e.javaClass.simpleName}")
        }
    }

    override fun onPause() {
        super.onPause()
        glSurfaceView.onPause()
        synchronized(sessionLock) {
            session?.pause()
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        synchronized(sessionLock) {
            session?.close()
            session = null
            textureSetForSession = null
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == CAMERA_PERMISSION_CODE) {
            if (grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                permissionRequested = false
            } else {
                updateStatus("Camera permission is required for ARCore Raw Depth.")
            }
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0.05f, 0.05f, 0.05f, 1.0f)

        val texIds = IntArray(1)
        GLES20.glGenTextures(1, texIds, 0)
        cameraTextureId = texIds[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTextureId)
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES20.GL_TEXTURE_WRAP_S,
            GLES20.GL_CLAMP_TO_EDGE
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES20.GL_TEXTURE_WRAP_T,
            GLES20.GL_CLAMP_TO_EDGE
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES20.GL_TEXTURE_MIN_FILTER,
            GLES20.GL_LINEAR
        )
        GLES20.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES20.GL_TEXTURE_MAG_FILTER,
            GLES20.GL_LINEAR
        )

        val vertexShader = compileShader(GLES20.GL_VERTEX_SHADER, VERTEX_SHADER)
        val fragmentShader = compileShader(GLES20.GL_FRAGMENT_SHADER, FRAGMENT_SHADER)
        shaderProgram = GLES20.glCreateProgram().also { program ->
            GLES20.glAttachShader(program, vertexShader)
            GLES20.glAttachShader(program, fragmentShader)
            GLES20.glLinkProgram(program)
        }
        positionAttrib = GLES20.glGetAttribLocation(shaderProgram, "a_Position")
        texCoordAttrib = GLES20.glGetAttribLocation(shaderProgram, "a_TexCoord")
        textureUniform = GLES20.glGetUniformLocation(shaderProgram, "u_Texture")

        synchronized(sessionLock) {
            textureSetForSession = null
            texCoordsInitialized = false
        }
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, width, height)
        viewportWidth = width
        viewportHeight = height
        viewportChanged = true
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        val displayRotation = getCurrentDisplayRotation()
        var pendingStatus: String? = null

        synchronized(sessionLock) {
            val activeSession = session ?: return
            if (cameraTextureId == -1) return

            try {
                if (textureSetForSession !== activeSession) {
                    activeSession.setCameraTextureName(cameraTextureId)
                    textureSetForSession = activeSession
                    texCoordsInitialized = false
                }

                if (viewportChanged || displayRotation != lastDisplayRotation) {
                    activeSession.setDisplayGeometry(displayRotation, viewportWidth, viewportHeight)
                    viewportChanged = false
                    lastDisplayRotation = displayRotation
                    texCoordsInitialized = false
                }

                val frame = activeSession.update()
                drawCameraBackground(frame)

                val nowMs = SystemClock.elapsedRealtime()
                if (nowMs - lastUiUpdateMs >= 200L) {
                    lastUiUpdateMs = nowMs
                    pendingStatus = buildDepthStatus(frame)
                }
            } catch (e: CameraNotAvailableException) {
                pendingStatus = "Camera lost. Pause and reopen app."
            } catch (e: Exception) {
                pendingStatus = "Frame error: ${e.message ?: e.javaClass.simpleName}"
            }
        }

        if (pendingStatus != null) {
            updateStatus(pendingStatus!!)
        }
    }

    private fun drawCameraBackground(frame: Frame) {
        if (!texCoordsInitialized || frame.hasDisplayGeometryChanged()) {
            quadCoords.position(0)
            quadTexCoords.position(0)
            frame.transformCoordinates2d(
                Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES,
                quadCoords,
                Coordinates2d.TEXTURE_NORMALIZED,
                quadTexCoords
            )
            texCoordsInitialized = true
        }

        GLES20.glDisable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthMask(false)

        GLES20.glUseProgram(shaderProgram)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTextureId)
        GLES20.glUniform1i(textureUniform, 0)

        quadCoords.position(0)
        quadTexCoords.position(0)
        GLES20.glVertexAttribPointer(positionAttrib, 2, GLES20.GL_FLOAT, false, 0, quadCoords)
        GLES20.glVertexAttribPointer(texCoordAttrib, 2, GLES20.GL_FLOAT, false, 0, quadTexCoords)
        GLES20.glEnableVertexAttribArray(positionAttrib)
        GLES20.glEnableVertexAttribArray(texCoordAttrib)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

        GLES20.glDisableVertexAttribArray(positionAttrib)
        GLES20.glDisableVertexAttribArray(texCoordAttrib)
    }

    private fun buildDepthStatus(frame: Frame): String {
        val tracking = frame.camera.trackingState
        if (tracking != TrackingState.TRACKING) {
            return "Tracking: $tracking\nMove phone gently over a textured floor."
        }

        return try {
            frame.acquireRawDepthImage16Bits().use { depthImage ->
                frame.acquireRawDepthConfidenceImage().use { confImage ->
                    val width = minOf(depthImage.width, confImage.width)
                    val height = minOf(depthImage.height, confImage.height)
                    if (width == 0 || height == 0) {
                        return "Raw Depth image is empty."
                    }

                    val isFresh = depthImage.timestamp == frame.timestamp

                    val depthPlane = depthImage.planes[0]
                    val confPlane = confImage.planes[0]
                    val depthBuf = depthPlane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                    val confBuf = confPlane.buffer.duplicate()
                    val depthLimit = depthBuf.limit()
                    val confLimit = confBuf.limit()

                    var highConfPixels = 0
                    val totalPixels = width * height

                    for (y in 0 until height) {
                        val dRow = y * depthPlane.rowStride
                        val cRow = y * confPlane.rowStride
                        for (x in 0 until width) {
                            val dOff = dRow + x * depthPlane.pixelStride
                            val cOff = cRow + x * confPlane.pixelStride
                            if (dOff + 1 >= depthLimit || cOff >= confLimit) continue
                            val depthMm = depthBuf.getShort(dOff).toInt() and 0xFFFF
                            val conf = confBuf.get(cOff).toInt() and 0xFF
                            if (depthMm > 0 && conf >= HIGH_CONF_THRESHOLD) {
                                highConfPixels++
                            }
                        }
                    }

                    val highConfPct = (highConfPixels * 100f) / totalPixels

                    patchSamples.clear()
                    val cx = width / 2
                    val cy = height / 2
                    val yStart = maxOf(0, cy - 2)
                    val yEnd = minOf(height - 1, cy + 2)
                    val xStart = maxOf(0, cx - 2)
                    val xEnd = minOf(width - 1, cx + 2)

                    for (y in yStart..yEnd) {
                        val dRow = y * depthPlane.rowStride
                        val cRow = y * confPlane.rowStride
                        for (x in xStart..xEnd) {
                            val dOff = dRow + x * depthPlane.pixelStride
                            val cOff = cRow + x * confPlane.pixelStride
                            if (dOff + 1 >= depthLimit || cOff >= confLimit) continue
                            val depthMm = depthBuf.getShort(dOff).toInt() and 0xFFFF
                            val conf = confBuf.get(cOff).toInt() and 0xFF
                            if (depthMm > 0 && conf >= HIGH_CONF_THRESHOLD) {
                                patchSamples.add(depthMm)
                            }
                        }
                    }

                    val centerLine = if (patchSamples.isEmpty()) {
                        "Center dist: -- (sway phone gently)"
                    } else {
                        patchSamples.sort()
                        val medianCm = patchSamples[patchSamples.size / 2] / 10.0f
                        val rangeHint = when {
                            medianCm < 50f -> "too close"
                            medianCm > 500f -> "too far"
                            else -> "good range"
                        }
                        String.format(
                            Locale.US,
                            "Center dist: %.1f cm (%s)",
                            medianCm,
                            rangeHint
                        )
                    }

                    val freshnessLabel = if (isFresh) "FRESH" else "REPROJECTED"
                    String.format(
                        Locale.US,
                        "Tracking: OK | Depth: %dx%d (%s)\nHigh-conf pixels: %.1f%%\n%s",
                        width,
                        height,
                        freshnessLabel,
                        highConfPct,
                        centerLine
                    )
                }
            }
        } catch (_: NotYetAvailableException) {
            "Tracking: OK\nWaiting for Raw Depth... gently sway phone left/right."
        }
    }

    private fun getCurrentDisplayRotation(): Int {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            display?.rotation ?: Surface.ROTATION_0
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.rotation
        }
    }

    private fun updateStatus(message: String) {
        runOnUiThread {
            statusText.text = message
        }
    }

    private fun compileShader(type: Int, source: String): Int {
        return GLES20.glCreateShader(type).also { shader ->
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
        }
    }

    companion object {
        private const val CAMERA_PERMISSION_CODE = 1001
        private const val HIGH_CONF_THRESHOLD = 128

        private val QUAD_COORDS = floatArrayOf(
            -1.0f, -1.0f,
            +1.0f, -1.0f,
            -1.0f, +1.0f,
            +1.0f, +1.0f
        )

        private const val VERTEX_SHADER = """
            attribute vec4 a_Position;
            attribute vec2 a_TexCoord;
            varying vec2 v_TexCoord;
            void main() {
                gl_Position = a_Position;
                v_TexCoord = a_TexCoord;
            }
        """

        private const val FRAGMENT_SHADER = """
            #extension GL_OES_EGL_image_external : require
            precision mediump float;
            varying vec2 v_TexCoord;
            uniform samplerExternalOES u_Texture;
            void main() {
                gl_FragColor = texture2D(u_Texture, v_TexCoord);
            }
        """
    }
}
