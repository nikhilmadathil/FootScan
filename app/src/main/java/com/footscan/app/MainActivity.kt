package com.footscan.app

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.Image
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.Build
import android.os.Bundle
import android.os.SystemClock
import android.view.Gravity
import android.view.Surface
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.TextView
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.CameraNotAvailableException
import com.google.ar.core.exceptions.NotYetAvailableException
import com.google.ar.core.exceptions.UnavailableException
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

class MainActivity : Activity(), GLSurfaceView.Renderer {

    private lateinit var glSurfaceView: GLSurfaceView
    private lateinit var guideOverlay: GuideBoxView
    private lateinit var statusText: TextView
    private lateinit var scanButton: Button

    private lateinit var resultContainer: LinearLayout
    private lateinit var resultImageView: ImageView
    private lateinit var resultTitleText: TextView
    private lateinit var resultDetailText: TextView
    private lateinit var scanAgainButton: Button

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
    private var scanUnlockedAtMs = 0L

    private val captureRequested = AtomicBoolean(false)
    private val isProcessing = AtomicBoolean(false)
    private val workerExecutor = Executors.newSingleThreadExecutor()

    // Accessed only on workerExecutor
    private var interpreter: Interpreter? = null
    private var modelInitError: String? = null
    private var inputBuffer: ByteBuffer? = null
    private var outputBuffer: ByteBuffer? = null

    private var currentResultBitmap: Bitmap? = null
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

    private val srcViewPts: FloatBuffer = ByteBuffer
        .allocateDirect(6 * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    private val dstImgPts: FloatBuffer = ByteBuffer
        .allocateDirect(6 * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        val density = resources.displayMetrics.density
        val padH = (14 * density).toInt()
        val padV = (10 * density).toInt()
        val margin = (16 * density).toInt()
        val topMargin = (56 * density).toInt()
        val bottomMargin = (44 * density).toInt()

        glSurfaceView = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(this@MainActivity)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }

        guideOverlay = GuideBoxView(this)

        statusText = TextView(this).apply {
            text = "FootScan\nStarting camera & loading AI model..."
            setTextColor(Color.WHITE)
            background = roundedBg(Color.argb(185, 0, 0, 0), 12f * density)
            textSize = 13f
            typeface = Typeface.MONOSPACE
            setPadding(padH, padV, padH, padV)
        }

        scanButton = Button(this).apply {
            text = "SCAN FOOT"
            setTextColor(Color.WHITE)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            isAllCaps = false
            background = roundedBg(Color.rgb(22, 163, 74), 28f * density)
            setPadding((28 * density).toInt(), (14 * density).toInt(), (28 * density).toInt(), (14 * density).toInt())
            setOnClickListener { onScanTapped() }
        }

        // Result overlay shown after a scan completes
        resultImageView = ImageView(this).apply {
            scaleType = ImageView.ScaleType.FIT_CENTER
            setBackgroundColor(Color.BLACK)
        }

        resultTitleText = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 20f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
        }

        resultDetailText = TextView(this).apply {
            setTextColor(Color.rgb(220, 220, 220))
            textSize = 13f
            typeface = Typeface.MONOSPACE
            gravity = Gravity.CENTER
            setPadding(0, (6 * density).toInt(), 0, 0)
        }

        val infoCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(Color.argb(230, 24, 24, 27), 14f * density)
            setPadding(padH, padV, padH, padV)
            addView(resultTitleText)
            addView(resultDetailText)
        }

        scanAgainButton = Button(this).apply {
            text = "SCAN AGAIN"
            setTextColor(Color.WHITE)
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            isAllCaps = false
            background = roundedBg(Color.rgb(37, 99, 235), 28f * density)
            setPadding((28 * density).toInt(), (14 * density).toInt(), (28 * density).toInt(), (14 * density).toInt())
            setOnClickListener { hideResultAndResumeLive() }
        }

        resultContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.rgb(12, 12, 14))
            visibility = View.GONE
            isClickable = true
            isFocusable = true
            setPadding(margin, topMargin, margin, bottomMargin)
            addView(
                resultImageView,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    0,
                    1f
                )
            )
            addView(
                infoCard,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    this.topMargin = (14 * density).toInt()
                }
            )
            addView(
                scanAgainButton,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    gravity = Gravity.CENTER_HORIZONTAL
                    this.topMargin = (14 * density).toInt()
                }
            )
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
                guideOverlay,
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
            addView(
                scanButton,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.WRAP_CONTENT,
                    FrameLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
                    this.bottomMargin = (44 * density).toInt()
                }
            )
            addView(
                resultContainer,
                FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT,
                    FrameLayout.LayoutParams.MATCH_PARENT
                )
            )
        }

        setContentView(root)

        // Preload LiteRT model off the UI thread
        workerExecutor.execute { ensureModelLoaded() }
    }

    private fun roundedBg(color: Int, radiusPx: Float): GradientDrawable {
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusPx
            setColor(color)
        }
    }

    private fun onScanTapped() {
        if (isProcessing.get()) return
        if (resultContainer.visibility == View.VISIBLE) return
        if (SystemClock.elapsedRealtime() < scanUnlockedAtMs) return
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return

        isProcessing.set(true)
        captureRequested.set(true)
        scanButton.isEnabled = false
        scanButton.text = "SCANNING..."
    }

    private fun resetScanButton() {
        isProcessing.set(false)
        captureRequested.set(false)
        if (!isFinishing && !isDestroyed) {
            runOnUiThread {
                scanButton.isEnabled = true
                scanButton.text = "SCAN FOOT"
            }
        }
    }

    private fun hideResultAndResumeLive() {
        resultContainer.visibility = View.GONE
        resultImageView.setImageBitmap(null)
        currentResultBitmap = null
        guideOverlay.visibility = View.VISIBLE
        statusText.visibility = View.VISIBLE
        scanButton.visibility = View.VISIBLE
        scanUnlockedAtMs = SystemClock.elapsedRealtime() + 500L
        resetScanButton()
    }

    private fun ensureModelLoaded(): Boolean {
        if (interpreter != null) return true
        if (modelInitError != null) return false

        return try {
            val buffer = loadModelBuffer()
            val options = Interpreter.Options().apply {
                setNumThreads(4)
            }
            val interp = Interpreter(buffer, options)
            interpreter = interp
            inputBuffer = ByteBuffer
                .allocateDirect(1 * MODEL_SIZE * MODEL_SIZE * 3 * 4)
                .order(ByteOrder.nativeOrder())
            outputBuffer = ByteBuffer
                .allocateDirect(1 * MODEL_SIZE * MODEL_SIZE * 1 * 4)
                .order(ByteOrder.nativeOrder())
            true
        } catch (t: Throwable) {
            modelInitError = "${t.javaClass.simpleName}: ${t.message ?: "unknown error"}"
            false
        }
    }

    private fun loadModelBuffer(): ByteBuffer {
        return try {
            assets.openFd(MODEL_FILE).use { afd ->
                FileInputStream(afd.fileDescriptor).use { fis ->
                    fis.channel.map(
                        FileChannel.MapMode.READ_ONLY,
                        afd.startOffset,
                        afd.declaredLength
                    )
                }
            }
        } catch (_: Exception) {
            val bytes = assets.open(MODEL_FILE).use { it.readBytes() }
            ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder()).apply {
                put(bytes)
                rewind()
            }
        }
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
                    planeFindingMode = Config.PlaneFindingMode.HORIZONTAL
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
        workerExecutor.execute {
            interpreter?.close()
            interpreter = null
        }
        workerExecutor.shutdown()
        currentResultBitmap?.recycle()
        currentResultBitmap = null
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
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)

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
        var snapshotToProcess: CapturedSnapshot? = null
        var captureErrorMsg: String? = null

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

                if (captureRequested.compareAndSet(true, false)) {
                    try {
                        snapshotToProcess = captureSnapshot(activeSession, frame)
                    } catch (e: Exception) {
                        captureErrorMsg = e.message ?: e.javaClass.simpleName
                    }
                }

                val nowMs = SystemClock.elapsedRealtime()
                if (nowMs - lastUiUpdateMs >= 220L) {
                    lastUiUpdateMs = nowMs
                    pendingStatus = buildLiveStatus(activeSession, frame)
                }
            } catch (e: CameraNotAvailableException) {
                pendingStatus = "Camera lost. Pause and reopen app."
                if (captureRequested.compareAndSet(true, false)) {
                    captureErrorMsg = "Camera not available."
                }
            } catch (e: Exception) {
                pendingStatus = "Frame error: ${e.message ?: e.javaClass.simpleName}"
            }
        }

        if (captureErrorMsg != null) {
            updateStatus("Cannot scan yet:\n$captureErrorMsg")
            resetScanButton()
        } else if (snapshotToProcess != null) {
            val snap = snapshotToProcess!!
            workerExecutor.execute { processSnapshot(snap) }
        } else if (pendingStatus != null) {
            updateStatus(pendingStatus!!)
        }
    }

    private fun captureSnapshot(activeSession: Session, frame: Frame): CapturedSnapshot {
        if (frame.camera.trackingState != TrackingState.TRACKING) {
            throw IllegalStateException("Tracking not ready. Move phone gently over the floor.")
        }

        val box = guideOverlay.boxBounds
        if (box.size <= 10f) {
            throw IllegalStateException("Guide box not ready yet. Try again.")
        }

        val intrinsics = frame.camera.imageIntrinsics
        val focal = intrinsics.focalLength
        val principal = intrinsics.principalPoint
        val dims = intrinsics.imageDimensions
        val camPose = frame.camera.pose

        // Map top-left, top-right, bottom-left of the square guide box to CPU image pixels
        srcViewPts.position(0)
        srcViewPts.put(box.left)
        srcViewPts.put(box.top)
        srcViewPts.put(box.left + box.size)
        srcViewPts.put(box.top)
        srcViewPts.put(box.left)
        srcViewPts.put(box.top + box.size)
        srcViewPts.position(0)
        dstImgPts.position(0)
        frame.transformCoordinates2d(
            Coordinates2d.VIEW,
            srcViewPts,
            Coordinates2d.IMAGE_PIXELS,
            dstImgPts
        )
        val p00x = dstImgPts.get(0)
        val p00y = dstImgPts.get(1)
        val p10x = dstImgPts.get(2)
        val p10y = dstImgPts.get(3)
        val p01x = dstImgPts.get(4)
        val p01y = dstImgPts.get(5)

        // Find horizontal floor plane Y via hitTest at box center, then fallback to tracked planes
        val centerX = box.left + box.size * 0.5f
        val centerY = box.top + box.size * 0.5f
        var hitPlaneY: Float? = null
        val hits = frame.hitTest(centerX, centerY)
        for (hit in hits) {
            val trackable = hit.trackable
            if (trackable is Plane &&
                trackable.type == Plane.Type.HORIZONTAL_UPWARD_FACING &&
                trackable.isPoseInPolygon(hit.hitPose)
            ) {
                hitPlaneY = hit.hitPose.ty()
                break
            }
        }
        if (hitPlaneY == null) {
            var bestDy = Float.MAX_VALUE
            for (plane in activeSession.getAllTrackables(Plane::class.java)) {
                if (plane.trackingState == TrackingState.TRACKING &&
                    plane.type == Plane.Type.HORIZONTAL_UPWARD_FACING
                ) {
                    val dy = camPose.ty() - plane.centerPose.ty()
                    if (dy in 0.25f..3.0f && dy < bestDy) {
                        bestDy = dy
                        hitPlaneY = plane.centerPose.ty()
                    }
                }
            }
        }

        // Copy CPU camera image (YUV_420_888) and close immediately
        val imgW: Int
        val imgH: Int
        val yBytes: ByteArray
        val uBytes: ByteArray
        val vBytes: ByteArray
        val yRowStride: Int
        val yPixelStride: Int
        val uRowStride: Int
        val uPixelStride: Int
        val vRowStride: Int
        val vPixelStride: Int

        try {
            frame.acquireCameraImage().use { image ->
                imgW = image.width
                imgH = image.height
                val yPlane = image.planes[0]
                val uPlane = image.planes[1]
                val vPlane = image.planes[2]
                yRowStride = yPlane.rowStride
                yPixelStride = yPlane.pixelStride
                uRowStride = uPlane.rowStride
                uPixelStride = uPlane.pixelStride
                vRowStride = vPlane.rowStride
                vPixelStride = vPlane.pixelStride
                yBytes = copyPlaneBytes(yPlane)
                uBytes = copyPlaneBytes(uPlane)
                vBytes = copyPlaneBytes(vPlane)
            }
        } catch (_: NotYetAvailableException) {
            throw IllegalStateException("Camera image not ready yet. Tap SCAN FOOT again.")
        }

        // Copy Raw Depth + Confidence if available and close immediately
        var depthW = 0
        var depthH = 0
        var depthMm: IntArray? = null
        var depthConf: ByteArray? = null
        try {
            frame.acquireRawDepthImage16Bits().use { depthImg ->
                frame.acquireRawDepthConfidenceImage().use { confImg ->
                    depthW = min(depthImg.width, confImg.width)
                    depthH = min(depthImg.height, confImg.height)
                    if (depthW > 0 && depthH > 0) {
                        val dPlane = depthImg.planes[0]
                        val cPlane = confImg.planes[0]
                        val dBuf = dPlane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                        val cBuf = cPlane.buffer.duplicate()
                        val dLim = dBuf.limit()
                        val cLim = cBuf.limit()
                        val dm = IntArray(depthW * depthH)
                        val dc = ByteArray(depthW * depthH)
                        for (y in 0 until depthH) {
                            val dRow = y * dPlane.rowStride
                            val cRow = y * cPlane.rowStride
                            val dstRow = y * depthW
                            for (x in 0 until depthW) {
                                val dOff = dRow + x * dPlane.pixelStride
                                val cOff = cRow + x * cPlane.pixelStride
                                if (dOff + 1 < dLim && cOff < cLim) {
                                    dm[dstRow + x] = dBuf.getShort(dOff).toInt() and 0xFFFF
                                    dc[dstRow + x] = cBuf.get(cOff)
                                }
                            }
                        }
                        depthMm = dm
                        depthConf = dc
                    }
                }
            }
        } catch (_: NotYetAvailableException) {
            // Fall back to tracked ARCore Plane if available
        }

        if (depthMm == null && hitPlaneY == null) {
            throw IllegalStateException("Floor depth not ready — sway phone left/right first.")
        }

        return CapturedSnapshot(
            imgW = imgW,
            imgH = imgH,
            intrW = dims[0],
            intrH = dims[1],
            fx = focal[0],
            fy = focal[1],
            cx = principal[0],
            cy = principal[1],
            camPose = camPose,
            p00x = p00x,
            p00y = p00y,
            p10x = p10x,
            p10y = p10y,
            p01x = p01x,
            p01y = p01y,
            yBytes = yBytes,
            uBytes = uBytes,
            vBytes = vBytes,
            yRowStride = yRowStride,
            yPixelStride = yPixelStride,
            uRowStride = uRowStride,
            uPixelStride = uPixelStride,
            vRowStride = vRowStride,
            vPixelStride = vPixelStride,
            depthW = depthW,
            depthH = depthH,
            depthMm = depthMm,
            depthConf = depthConf,
            hitPlaneY = hitPlaneY
        )
    }

    private fun copyPlaneBytes(plane: Image.Plane): ByteArray {
        val buf = plane.buffer.duplicate()
        buf.position(0)
        val bytes = ByteArray(buf.remaining())
        buf.get(bytes)
        return bytes
    }

    private fun processSnapshot(snap: CapturedSnapshot) {
        try {
            if (!ensureModelLoaded()) {
                updateStatus("AI model load error:\n${modelInitError ?: "unknown"}")
                resetScanButton()
                return
            }

            val interp = interpreter!!
            val inBuf = inputBuffer!!
            val outBuf = outputBuffer!!

            val exX = (snap.p10x - snap.p00x) / MODEL_SIZE
            val exY = (snap.p10y - snap.p00y) / MODEL_SIZE
            val eyX = (snap.p01x - snap.p00x) / MODEL_SIZE
            val eyY = (snap.p01y - snap.p01y) // replaced below
            val realEyY = (snap.p01y - snap.p00y) / MODEL_SIZE
            val det = exX * realEyY - exY * eyX
            if (abs(det) < 1e-6f) {
                updateStatus("Invalid camera geometry. Try scanning again.")
                resetScanButton()
                return
            }

            // 1. Sample upright 384x384 RGB crop matching the guide box
            val rgbPixels = IntArray(MODEL_SIZE * MODEL_SIZE)
            inBuf.rewind()
            for (my in 0 until MODEL_SIZE) {
                val fy = my + 0.5f
                for (mx in 0 until MODEL_SIZE) {
                    val fx = mx + 0.5f
                    val u = (snap.p00x + fx * exX + fy * eyX).toInt().coerceIn(0, snap.imgW - 1)
                    val v = (snap.p00y + fx * exY + fy * realEyY).toInt().coerceIn(0, snap.imgH - 1)

                    val yIdx = v * snap.yRowStride + u * snap.yPixelStride
                    val uvX = u / 2
                    val uvY = v / 2
                    val uIdx = uvY * snap.uRowStride + uvX * snap.uPixelStride
                    val vIdx = uvY * snap.vRowStride + uvX * snap.vPixelStride

                    val yVal = if (yIdx in snap.yBytes.indices) snap.yBytes[yIdx].toInt() and 0xFF else 0
                    val uVal = if (uIdx in snap.uBytes.indices) (snap.uBytes[uIdx].toInt() and 0xFF) - 128 else 0
                    val vVal = if (vIdx in snap.vBytes.indices) (snap.vBytes[vIdx].toInt() and 0xFF) - 128 else 0

                    val r = (yVal + 1.402f * vVal).roundToInt().coerceIn(0, 255)
                    val g = (yVal - 0.344136f * uVal - 0.714136f * vVal).roundToInt().coerceIn(0, 255)
                    val b = (yVal + 1.772f * uVal).roundToInt().coerceIn(0, 255)

                    rgbPixels[my * MODEL_SIZE + mx] = Color.rgb(r, g, b)
                    inBuf.putFloat(r / 255f)
                    inBuf.putFloat(g / 255f)
                    inBuf.putFloat(b / 255f)
                }
            }

            // 2. Run LiteRT foot segmentation model
            val t0 = SystemClock.elapsedRealtime()
            inBuf.rewind()
            outBuf.rewind()
            interp.run(inBuf, outBuf)
            val inferMs = SystemClock.elapsedRealtime() - t0

            outBuf.rewind()
            val outFloats = outBuf.asFloatBuffer()
            val totalPixels = MODEL_SIZE * MODEL_SIZE
            val probs = FloatArray(totalPixels)
            outFloats.get(probs)

            // 3. Keep largest 4-connected foreground component
            val mask = extractLargestComponent(probs, 0.5f)
            var footPixels = 0
            var edgeTouches = 0
            for (my in 0 until MODEL_SIZE) {
                val row = my * MODEL_SIZE
                for (mx in 0 until MODEL_SIZE) {
                    if (mask[row + mx].toInt() == 1) {
                        footPixels++
                        if (my == 0 || my == MODEL_SIZE - 1 || mx == 0 || mx == MODEL_SIZE - 1) {
                            edgeTouches++
                        }
                    }
                }
            }

            val fillPct = (footPixels * 100f) / totalPixels
            if (fillPct < 2.0f) {
                showMessageAndReset("No foot detected inside the box.\nMove closer (60–80 cm) with good light.")
                return
            }

            // 4. Estimate 3D floor height Y using Raw Depth pixels OUTSIDE the foot mask
            val depthStats = estimateFloorFromRawDepth(
                snap = snap,
                mask = mask,
                probs = probs,
                exX = exX,
                exY = exY,
                eyX = eyX,
                eyY = realEyY,
                det = det
            )

            val floorY: Float
            val floorSource: String
            if (depthStats != null && depthStats.count >= 20) {
                floorY = depthStats.medianY
                floorSource = "RawDepth"
            } else if (snap.hitPlaneY != null) {
                floorY = snap.hitPlaneY
                floorSource = "Plane"
            } else {
                showMessageAndReset("Not enough floor depth yet.\nSway phone gently left/right and retry.")
                return
            }

            val camX = snap.camPose.tx()
            val camY = snap.camPose.ty()
            val camZ = snap.camPose.tz()
            val intrScaleX = snap.intrW.toFloat() / snap.imgW
            val intrScaleY = snap.intrH.toFloat() / snap.imgH

            // 5. Project foot pixels onto horizontal 3D floor plane (y = floorY)
            val floorXs = ArrayList<Double>(footPixels / 4 + 16)
            val floorZs = ArrayList<Double>(footPixels / 4 + 16)
            val boundaryXs = ArrayList<Double>(2048)
            val boundaryZs = ArrayList<Double>(2048)

            var sumX = 0.0
            var sumZ = 0.0
            val rayCam = FloatArray(3)

            for (my in 0 until MODEL_SIZE) {
                val fy = my + 0.5f
                val row = my * MODEL_SIZE
                for (mx in 0 until MODEL_SIZE) {
                    val idx = row + mx
                    if (mask[idx].toInt() != 1) continue

                    val isBoundary = (mx == 0 || mx == MODEL_SIZE - 1 || my == 0 || my == MODEL_SIZE - 1 ||
                        mask[idx - 1].toInt() == 0 || mask[idx + 1].toInt() == 0 ||
                        mask[idx - MODEL_SIZE].toInt() == 0 || mask[idx + MODEL_SIZE].toInt() == 0)
                    val sampleForPca = (mx and 1) == 0 && (my and 1) == 0

                    if (!isBoundary && !sampleForPca) continue

                    val fx = mx + 0.5f
                    val u = (snap.p00x + fx * exX + fy * eyX) * intrScaleX
                    val v = (snap.p00y + fx * exY + fy * realEyY) * intrScaleY
                    rayCam[0] = (u - snap.cx) / snap.fx
                    rayCam[1] = -(v - snap.cy) / snap.fy
                    rayCam[2] = -1.0f

                    val rayWorld = snap.camPose.rotateVector(rayCam)
                    if (rayWorld[1] >= -0.05f) continue
                    val t = (floorY - camY) / rayWorld[1]
                    if (t < 0.1f || t > 5.0f) continue

                    val wx = (camX + t * rayWorld[0]).toDouble()
                    val wz = (camZ + t * rayWorld[2]).toDouble()

                    if (sampleForPca) {
                        floorXs.add(wx)
                        floorZs.add(wz)
                        sumX += wx
                        sumZ += wz
                    }
                    if (isBoundary) {
                        boundaryXs.add(wx)
                        boundaryZs.add(wz)
                    }
                }
            }

            if (floorXs.size < 30 || boundaryXs.size < 20) {
                showMessageAndReset("Could not project foot onto the floor.\nHold phone higher & flatter over your foot.")
                return
            }

            val meanX = sumX / floorXs.size
            val meanZ = sumZ / floorXs.size
            var covXX = 0.0
            var covZZ = 0.0
            var covXZ = 0.0
            for (i in floorXs.indices) {
                val dx = floorXs[i] - meanX
                val dz = floorZs[i] - meanZ
                covXX += dx * dx
                covZZ += dz * dz
                covXZ += dx * dz
            }

            val theta = 0.5 * atan2(2.0 * covXZ, covXX - covZZ)
            val ux = cos(theta)
            val uz = sin(theta)
            val vx = -uz
            val vz = ux

            var minLen = Double.POSITIVE_INFINITY
            var maxLen = Double.NEGATIVE_INFINITY
            var minWid = Double.POSITIVE_INFINITY
            var maxWid = Double.NEGATIVE_INFINITY

            for (i in boundaryXs.indices) {
                val dx = boundaryXs[i] - meanX
                val dz = boundaryZs[i] - meanZ
                val pLen = dx * ux + dz * uz
                val pWid = dx * vx + dz * vz
                if (pLen < minLen) minLen = pLen
                if (pLen > maxLen) maxLen = pLen
                if (pWid < minWid) minWid = pWid
                if (pWid > maxWid) maxWid = pWid
            }

            val lengthCm = ((maxLen - minLen) * 100.0).toFloat()
            val widthCm = ((maxWid - minWid) * 100.0).toFloat()

            // 6. Render annotated overlay photo (768x768)
            val invCamPose = snap.camPose.inverse()
            val outBmp = renderAnnotatedBitmap(
                rgbPixels = rgbPixels,
                mask = mask,
                invCamPose = invCamPose,
                snap = snap,
                exX = exX,
                exY = exY,
                eyX = eyX,
                eyY = realEyY,
                det = det,
                intrScaleX = intrScaleX,
                intrScaleY = intrScaleY,
                floorY = floorY,
                meanX = meanX,
                meanZ = meanZ,
                ux = ux,
                uz = uz,
                vx = vx,
                vz = vz,
                minLen = minLen,
                maxLen = maxLen,
                minWid = minWid,
                maxWid = maxWid
            )

            val depthHeightCm = depthStats?.let { (camY - it.medianY) * 100f }
            val planeHeightCm = snap.hitPlaneY?.let { (camY - it) * 100f }
            val usedHeightCm = (camY - floorY) * 100f

            val lines = ArrayList<String>()
            val dStr = depthHeightCm?.let { String.format(Locale.US, "%.1f cm", it) } ?: "--"
            val pStr = planeHeightCm?.let { String.format(Locale.US, "%.1f cm", it) } ?: "--"
            lines.add(String.format(Locale.US, "Floor used: %.1f cm (%s) | AI: %d ms", usedHeightCm, floorSource, inferMs))
            lines.add("RawDepth: $dStr | ARCore Plane: $pStr")

            if (depthStats != null && depthStats.spreadCm > 4.0f) {
                lines.add(String.format(Locale.US, "Tip: Floor depth spread is %.1f cm — sway gently.", depthStats.spreadCm))
            }
            if (depthHeightCm != null && planeHeightCm != null && abs(depthHeightCm - planeHeightCm) > 4.0f) {
                lines.add("Tip: Depth & Plane disagree >4 cm — retry on textured floor.")
            }
            if (edgeTouches > 10) {
                lines.add("Tip: Foot mask touched box edge — move phone slightly higher.")
            }
            if (fillPct > 75f) {
                lines.add("Tip: Foot fills most of the box — step back slightly.")
            }

            val title = String.format(Locale.US, "Length: %.1f cm   |   Width: %.1f cm", lengthCm, widthCm)
            val detail = lines.joinToString("\n")

            if (!isFinishing && !isDestroyed) {
                runOnUiThread {
                    resultImageView.setImageBitmap(outBmp)
                    currentResultBitmap = outBmp
                    resultTitleText.text = title
                    resultDetailText.text = detail
                    guideOverlay.visibility = View.GONE
                    statusText.visibility = View.GONE
                    scanButton.visibility = View.GONE
                    scanButton.isEnabled = false
                    scanButton.text = "SCAN FOOT"
                    resultContainer.visibility = View.VISIBLE
                }
            } else {
                outBmp.recycle()
            }
        } catch (t: Throwable) {
            showMessageAndReset("Scan error:\n${t.javaClass.simpleName}: ${t.message ?: "unknown"}")
        }
    }

    private fun extractLargestComponent(probs: FloatArray, threshold: Float): ByteArray {
        val total = MODEL_SIZE * MODEL_SIZE
        val labels = IntArray(total)
        val queue = IntArray(total)
        var bestLabel = 0
        var bestArea = 0
        var nextLabel = 1

        for (i in 0 until total) {
            if (probs[i] < threshold || labels[i] != 0) continue

            val label = nextLabel++
            var head = 0
            var tail = 0
            queue[tail++] = i
            labels[i] = label

            while (head < tail) {
                val cur = queue[head++]
                val x = cur % MODEL_SIZE
                val y = cur / MODEL_SIZE

                if (x > 0) {
                    val nb = cur - 1
                    if (probs[nb] >= threshold && labels[nb] == 0) {
                        labels[nb] = label
                        queue[tail++] = nb
                    }
                }
                if (x + 1 < MODEL_SIZE) {
                    val nb = cur + 1
                    if (probs[nb] >= threshold && labels[nb] == 0) {
                        labels[nb] = label
                        queue[tail++] = nb
                    }
                }
                if (y > 0) {
                    val nb = cur - MODEL_SIZE
                    if (probs[nb] >= threshold && labels[nb] == 0) {
                        labels[nb] = label
                        queue[tail++] = nb
                    }
                }
                if (y + 1 < MODEL_SIZE) {
                    val nb = cur + MODEL_SIZE
                    if (probs[nb] >= threshold && labels[nb] == 0) {
                        labels[nb] = label
                        queue[tail++] = nb
                    }
                }
            }

            if (tail > bestArea) {
                bestArea = tail
                bestLabel = label
            }
        }

        val mask = ByteArray(total)
        if (bestLabel != 0) {
            for (i in 0 until total) {
                if (labels[i] == bestLabel) mask[i] = 1
            }
        }
        return mask
    }

    private fun estimateFloorFromRawDepth(
        snap: CapturedSnapshot,
        mask: ByteArray,
        probs: FloatArray,
        exX: Float,
        exY: Float,
        eyX: Float,
        eyY: Float,
        det: Float
    ): FloorDepthStats? {
        val dm = snap.depthMm ?: return null
        val dc = snap.depthConf ?: return null
        if (snap.depthW <= 0 || snap.depthH <= 0) return null

        val scale = min(snap.imgW.toFloat() / snap.depthW, snap.imgH.toFloat() / snap.depthH)
        val offsetX = (snap.imgW - snap.depthW * scale) * 0.5f
        val offsetY = (snap.imgH - snap.depthH * scale) * 0.5f
        val intrScaleX = snap.intrW.toFloat() / snap.imgW
        val intrScaleY = snap.intrH.toFloat() / snap.imgH

        val floorYs = ArrayList<Float>(snap.depthW * snap.depthH / 2)
        val pCam = FloatArray(3)

        for (dy in 0 until snap.depthH) {
            val row = dy * snap.depthW
            val imgY = offsetY + (dy + 0.5f) * scale
            for (dx in 0 until snap.depthW) {
                val idx = row + dx
                val depthMm = dm[idx]
                val conf = dc[idx].toInt() and 0xFF
                if (depthMm < 250 || depthMm > 4000 || conf < HIGH_CONF_THRESHOLD) continue

                val imgX = offsetX + (dx + 0.5f) * scale

                // Skip depth points lying on or right next to the foot mask
                val du = imgX - snap.p00x
                val dv = imgY - snap.p00y
                val mx = (du * eyY - dv * eyX) / det - 0.5f
                val my = (exX * dv - exY * du) / det - 0.5f
                if (isNearFootMask(mask, probs, mx, my)) continue

                val dMeters = depthMm / 1000.0f
                val u = imgX * intrScaleX
                val v = imgY * intrScaleY
                pCam[0] = ((u - snap.cx) / snap.fx) * dMeters
                pCam[1] = (-(v - snap.cy) / snap.fy) * dMeters
                pCam[2] = -dMeters

                val pWorld = snap.camPose.transformPoint(pCam)
                floorYs.add(pWorld[1])
            }
        }

        if (floorYs.size < 20) return null
        floorYs.sort()
        val n = floorYs.size
        val median = floorYs[n / 2]
        val q25 = floorYs[n / 4]
        val q75 = floorYs[(n * 3) / 4]
        return FloorDepthStats(
            medianY = median,
            spreadCm = (q75 - q25) * 100f,
            count = n
        )
    }

    private fun isNearFootMask(mask: ByteArray, probs: FloatArray, mx: Float, my: Float): Boolean {
        val margin = 10
        if (mx < -margin || mx >= MODEL_SIZE + margin || my < -margin || my >= MODEL_SIZE + margin) {
            return false
        }
        val ix = mx.roundToInt().coerceIn(0, MODEL_SIZE - 1)
        val iy = my.roundToInt().coerceIn(0, MODEL_SIZE - 1)
        val centerIdx = iy * MODEL_SIZE + ix
        if (mask[centerIdx].toInt() == 1 || probs[centerIdx] >= 0.2f) return true

        val offsets = intArrayOf(-margin, margin)
        for (ox in offsets) {
            val cx = (ix + ox).coerceIn(0, MODEL_SIZE - 1)
            if (mask[iy * MODEL_SIZE + cx].toInt() == 1) return true
        }
        for (oy in offsets) {
            val cy = (iy + oy).coerceIn(0, MODEL_SIZE - 1)
            if (mask[cy * MODEL_SIZE + ix].toInt() == 1) return true
        }
        return false
    }

    private fun renderAnnotatedBitmap(
        rgbPixels: IntArray,
        mask: ByteArray,
        invCamPose: Pose,
        snap: CapturedSnapshot,
        exX: Float,
        exY: Float,
        eyX: Float,
        eyY: Float,
        det: Float,
        intrScaleX: Float,
        intrScaleY: Float,
        floorY: Float,
        meanX: Double,
        meanZ: Double,
        ux: Double,
        uz: Double,
        vx: Double,
        vz: Double,
        minLen: Double,
        maxLen: Double,
        minWid: Double,
        maxWid: Double
    ): Bitmap {
        val blended = IntArray(MODEL_SIZE * MODEL_SIZE)
        for (i in blended.indices) {
            val c = rgbPixels[i]
            if (mask[i].toInt() == 1) {
                val r = (Color.red(c) * 0.60f + 30f * 0.40f).roundToInt().coerceIn(0, 255)
                val g = (Color.green(c) * 0.60f + 225f * 0.40f).roundToInt().coerceIn(0, 255)
                val b = (Color.blue(c) * 0.60f + 95f * 0.40f).roundToInt().coerceIn(0, 255)
                blended[i] = Color.rgb(r, g, b)
            } else {
                blended[i] = c
            }
        }

        val smallBmp = Bitmap.createBitmap(blended, MODEL_SIZE, MODEL_SIZE, Bitmap.Config.ARGB_8888)
        val displaySize = MODEL_SIZE * 2
        val bigBmp = Bitmap.createScaledBitmap(smallBmp, displaySize, displaySize, true)
        smallBmp.recycle()

        val canvas = Canvas(bigBmp)
        val scale = displaySize.toFloat() / MODEL_SIZE

        fun floorToDisplay(wx: Double, wz: Double): FloatArray? {
            val pCam = invCamPose.transformPoint(floatArrayOf(wx.toFloat(), floorY, wz.toFloat()))
            if (pCam[2] >= -0.05f) return null
            val uIntr = snap.cx + snap.fx * (pCam[0] / -pCam[2])
            val vIntr = snap.cy - snap.fy * (pCam[1] / -pCam[2])
            val imgX = uIntr / intrScaleX
            val imgY = vIntr / intrScaleY
            val du = imgX - snap.p00x
            val dv = imgY - snap.p00y
            val mx = (du * eyY - dv * eyX) / det
            val my = (exX * dv - exY * du) / det
            return floatArrayOf(mx * scale, my * scale)
        }

        // Thin rotated caliper bounding box
        val c0 = floorToDisplay(meanX + minLen * ux + minWid * vx, meanZ + minLen * uz + minWid * vz)
        val c1 = floorToDisplay(meanX + maxLen * ux + minWid * vx, meanZ + maxLen * uz + minWid * vz)
        val c2 = floorToDisplay(meanX + maxLen * ux + maxWid * vx, meanZ + maxLen * uz + maxWid * vz)
        val c3 = floorToDisplay(meanX + minLen * ux + maxWid * vx, meanZ + minLen * uz + maxWid * vz)
        if (c0 != null && c1 != null && c2 != null && c3 != null) {
            val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.argb(200, 255, 255, 255)
                strokeWidth = 3f
                style = Paint.Style.STROKE
            }
            canvas.drawLine(c0[0], c0[1], c1[0], c1[1], boxPaint)
            canvas.drawLine(c1[0], c1[1], c2[0], c2[1], boxPaint)
            canvas.drawLine(c2[0], c2[1], c3[0], c3[1], boxPaint)
            canvas.drawLine(c3[0], c3[1], c0[0], c0[1], boxPaint)
        }

        val midLen = (minLen + maxLen) * 0.5
        val midWid = (minWid + maxWid) * 0.5

        // Red LENGTH caliper line
        val lA = floorToDisplay(meanX + minLen * ux + midWid * vx, meanZ + minLen * uz + midWid * vz)
        val lB = floorToDisplay(meanX + maxLen * ux + midWid * vx, meanZ + maxLen * uz + midWid * vz)
        if (lA != null && lB != null) {
            drawCaliperLine(canvas, lA, lB, Color.rgb(255, 65, 65))
        }

        // Cyan WIDTH caliper line
        val wA = floorToDisplay(meanX + midLen * ux + minWid * vx, meanZ + midLen * uz + minWid * vz)
        val wB = floorToDisplay(meanX + midLen * ux + maxWid * vx, meanZ + midLen * uz + maxWid * vz)
        if (wA != null && wB != null) {
            drawCaliperLine(canvas, wA, wB, Color.rgb(0, 220, 255))
        }

        return bigBmp
    }

    private fun drawCaliperLine(canvas: Canvas, a: FloatArray, b: FloatArray, color: Int) {
        val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            strokeWidth = 7f
            style = Paint.Style.STROKE
        }
        val dotFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = color
            style = Paint.Style.FILL
        }
        val dotRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            this.color = Color.WHITE
            strokeWidth = 3f
            style = Paint.Style.STROKE
        }
        canvas.drawLine(a[0], a[1], b[0], b[1], linePaint)
        canvas.drawCircle(a[0], a[1], 10f, dotFill)
        canvas.drawCircle(a[0], a[1], 10f, dotRing)
        canvas.drawCircle(b[0], b[1], 10f, dotFill)
        canvas.drawCircle(b[0], b[1], 10f, dotRing)
    }

    private fun showMessageAndReset(message: String) {
        updateStatus(message)
        resetScanButton()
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

    private fun buildLiveStatus(activeSession: Session, frame: Frame): String {
        val tracking = frame.camera.trackingState
        if (tracking != TrackingState.TRACKING) {
            return "Tracking: $tracking\nMove phone gently over a textured floor."
        }

        var hasPlane = false
        for (plane in activeSession.getAllTrackables(Plane::class.java)) {
            if (plane.trackingState == TrackingState.TRACKING &&
                plane.type == Plane.Type.HORIZONTAL_UPWARD_FACING
            ) {
                hasPlane = true
                break
            }
        }
        val planeLabel = if (hasPlane) "OK" else "..."

        return try {
            frame.acquireRawDepthImage16Bits().use { depthImage ->
                frame.acquireRawDepthConfidenceImage().use { confImage ->
                    val width = min(depthImage.width, confImage.width)
                    val height = min(depthImage.height, confImage.height)
                    if (width == 0 || height == 0) return "Raw Depth empty | Plane: $planeLabel"

                    val dPlane = depthImage.planes[0]
                    val cPlane = confImage.planes[0]
                    val dBuf = dPlane.buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
                    val cBuf = cPlane.buffer.duplicate()
                    val dLim = dBuf.limit()
                    val cLim = cBuf.limit()

                    var highConf = 0
                    val total = width * height
                    for (y in 0 until height) {
                        val dRow = y * dPlane.rowStride
                        val cRow = y * cPlane.rowStride
                        for (x in 0 until width) {
                            val dOff = dRow + x * dPlane.pixelStride
                            val cOff = cRow + x * cPlane.pixelStride
                            if (dOff + 1 >= dLim || cOff >= cLim) continue
                            val depthMm = dBuf.getShort(dOff).toInt() and 0xFFFF
                            val conf = cBuf.get(cOff).toInt() and 0xFF
                            if (depthMm > 0 && conf >= HIGH_CONF_THRESHOLD) highConf++
                        }
                    }
                    val confPct = (highConf * 100f) / total

                    patchSamples.clear()
                    val cx = width / 2
                    val cy = height / 2
                    for (y in max(0, cy - 2)..min(height - 1, cy + 2)) {
                        val dRow = y * dPlane.rowStride
                        val cRow = y * cPlane.rowStride
                        for (x in max(0, cx - 2)..min(width - 1, cx + 2)) {
                            val dOff = dRow + x * dPlane.pixelStride
                            val cOff = cRow + x * cPlane.pixelStride
                            if (dOff + 1 >= dLim || cOff >= cLim) continue
                            val depthMm = dBuf.getShort(dOff).toInt() and 0xFFFF
                            val conf = cBuf.get(cOff).toInt() and 0xFF
                            if (depthMm > 0 && conf >= HIGH_CONF_THRESHOLD) patchSamples.add(depthMm)
                        }
                    }

                    val distStr = if (patchSamples.isEmpty()) {
                        "--"
                    } else {
                        patchSamples.sort()
                        val cm = patchSamples[patchSamples.size / 2] / 10f
                        String.format(Locale.US, "%.1f cm", cm)
                    }

                    String.format(
                        Locale.US,
                        "Tracking: OK | Plane: %s | Conf: %.0f%%\nDist: %s — Place ONLY your foot in box",
                        planeLabel,
                        confPct,
                        distStr
                    )
                }
            }
        } catch (_: NotYetAvailableException) {
            "Tracking: OK | Plane: $planeLabel\nWaiting for depth — sway phone gently left/right."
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
        if (!isFinishing && !isDestroyed) {
            runOnUiThread {
                statusText.text = message
            }
        }
    }

    private fun compileShader(type: Int, source: String): Int {
        return GLES20.glCreateShader(type).also { shader ->
            GLES20.glShaderSource(shader, source)
            GLES20.glCompileShader(shader)
        }
    }

    private data class BoxBounds(val left: Float, val top: Float, val size: Float)

    private data class FloorDepthStats(val medianY: Float, val spreadCm: Float, val count: Int)

    private class CapturedSnapshot(
        val imgW: Int,
        val imgH: Int,
        val intrW: Int,
        val intrH: Int,
        val fx: Float,
        val fy: Float,
        val cx: Float,
        val cy: Float,
        val camPose: Pose,
        val p00x: Float,
        val p00y: Float,
        val p10x: Float,
        val p10y: Float,
        val p01x: Float,
        val p01y: Float,
        val yBytes: ByteArray,
        val uBytes: ByteArray,
        val vBytes: ByteArray,
        val yRowStride: Int,
        val yPixelStride: Int,
        val uRowStride: Int,
        val uPixelStride: Int,
        val vRowStride: Int,
        val vPixelStride: Int,
        val depthW: Int,
        val depthH: Int,
        val depthMm: IntArray?,
        val depthConf: ByteArray?,
        val hitPlaneY: Float?
    )

    private class GuideBoxView(context: Context) : View(context) {
        @Volatile
        var boxBounds: BoxBounds = BoxBounds(0f, 0f, 0f)
            private set

        private val dimPaint = Paint().apply {
            color = Color.argb(115, 0, 0, 0)
            style = Paint.Style.FILL
        }

        private val borderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(160, 255, 255, 255)
            strokeWidth = 2.5f
            style = Paint.Style.STROKE
        }

        private val cornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            strokeWidth = 7f
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
        }

        override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
            super.onSizeChanged(w, h, oldw, oldh)
            val size = min(w, h) * 0.86f
            val left = (w - size) * 0.5f
            val top = (h - size) * 0.5f
            boxBounds = BoxBounds(left, top, size)
        }

        override fun onDraw(canvas: Canvas) {
            val b = boxBounds
            if (b.size <= 0f) return
            val w = width.toFloat()
            val h = height.toFloat()
            val right = b.left + b.size
            val bottom = b.top + b.size

            // Dim outside the centered square
            canvas.drawRect(0f, 0f, w, b.top, dimPaint)
            canvas.drawRect(0f, bottom, w, h, dimPaint)
            canvas.drawRect(0f, b.top, b.left, bottom, dimPaint)
            canvas.drawRect(right, b.top, w, bottom, dimPaint)

            // Crisp border + corner brackets
            canvas.drawRect(b.left, b.top, right, bottom, borderPaint)
            val arm = b.size * 0.08f
            canvas.drawLine(b.left, b.top, b.left + arm, b.top, cornerPaint)
            canvas.drawLine(b.left, b.top, b.left, b.top + arm, cornerPaint)
            canvas.drawLine(right, b.top, right - arm, b.top, cornerPaint)
            canvas.drawLine(right, b.top, right, b.top + arm, cornerPaint)
            canvas.drawLine(b.left, bottom, b.left + arm, bottom, cornerPaint)
            canvas.drawLine(b.left, bottom, b.left, bottom - arm, cornerPaint)
            canvas.drawLine(right, bottom, right - arm, bottom, cornerPaint)
            canvas.drawLine(right, bottom, right, bottom - arm, cornerPaint)
        }
    }

    companion object {
        private const val CAMERA_PERMISSION_CODE = 1001
        private const val MODEL_FILE = "footscan.tflite"
        private const val MODEL_SIZE = 384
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
