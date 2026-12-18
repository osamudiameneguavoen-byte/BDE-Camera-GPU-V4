// Copyright 2013 The Flutter Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

package io.flutter.plugins.camera;

import static android.os.SystemClock.uptimeMillis;

import android.graphics.SurfaceTexture;
import android.opengl.EGL14;
import android.opengl.EGLConfig;
import android.opengl.EGLContext;
import android.opengl.EGLDisplay;
import android.opengl.EGLExt;
import android.opengl.EGLSurface;
import android.opengl.GLES11Ext;
import android.opengl.GLES20;
import android.opengl.GLUtils;
import android.opengl.Matrix;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.view.Surface;
import androidx.annotation.NonNull;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import io.flutter.plugins.camera.media.BdeFaceStream;
import com.google.mlkit.vision.face.Face;
import java.util.Map;
import java.util.HashMap;

/**
 * Renders video onto texture after performing a matrix rotation on each frame.
 *
 * <p>BdeArVideoRenderer is needed because when switching between cameras mid recording, the orientation
 * of the recording from the new camera usually becomes flipped. MediaRecorder has
 * setOrientationHint, but that cannot be called mid recording and therefore isn't useful. Android
 * Camera2 has no setDisplayOrientation on the camera itself as it is supposed to 'just work' (see
 * https://stackoverflow.com/questions/33479004/what-is-the-camera2-api-equivalent-of-setdisplayorientation).
 * Therefore it cannot be used to set the camera's orientation either.
 *
 * <p>This leaves the solution to be routing the recording through a surface texture and performing
 * a matrix transformation on it manually to get the correct orientation. This only happens when
 * setDescription is called mid video recording.
 */
public class BdeArVideoRenderer {

  static String TAG = "BdeArVideoRenderer";

  private static final String vertexShaderCode =
      "  precision highp float;\n"
          + "            attribute vec3 vertexPosition;\n"
          + "            attribute vec2 uvs;\n"
          + "            varying vec2 varUvs;\n"
          + "            uniform mat4 texMatrix;\n"
          + "            uniform mat4 mvp;\n"
          + "\n"
          + "            void main()\n"
          + "            {\n"
          + "                varUvs = (texMatrix * vec4(uvs.x, uvs.y, 0, 1.0)).xy;\n"
          + "                gl_Position = mvp * vec4(vertexPosition, 1.0);\n"
          + "            }";

  private static final String fragmentShaderCode =
      " #extension GL_OES_EGL_image_external : require\n"
          + "            precision mediump float;\n"
          + "\n"
          + "            varying vec2 varUvs;\n"
          + "            uniform samplerExternalOES texSampler;\n"
          + "\n"
          + "            void main()\n"
          + "            {\n"
          + "                vec4 c = texture2D(texSampler, varUvs);\n"
          + "                gl_FragColor = vec4(c.r, c.g, c.b, c.a);\n"
          + "            }";

  private final int[] textureHandles = new int[1];

  private final float[] vertices =
      new float[] {
        -1.0f, -1.0f, 0.0f, 0f, 0f, -1.0f, 1.0f, 0.0f, 0f, 1f, 1.0f, 1.0f, 0.0f, 1f, 1f, 1.0f,
        -1.0f, 0.0f, 1f, 0f
      };

  private final int[] indices = new int[] {2, 1, 0, 0, 3, 2};

  private int program;
  private int vertexHandle = 0;
  private final int[] bufferHandles = new int[2];
  private int uvsHandle = 0;
  private int texMatrixHandle = 0;
  private int mvpHandle = 0;

  EGLDisplay display;
  EGLContext context;
  EGLSurface surface;
  private Thread thread;
  private final Surface outputSurface;
  SurfaceTexture inputSurfaceTexture;
  private Surface inputSurface;

  private HandlerThread surfaceTextureFrameAvailableHandler;
  final Object surfaceTextureAvailableFrameLock = new Object();
  Boolean surfaceTextureFrameAvailable = false;

  final int recordingWidth;
  final int recordingHeight;
  private volatile int rotation = 0;
  private volatile int arInputRotation = 0;
  private volatile Throwable startupFailure;
  private volatile BdeFaceStream recordingFaceStream;
  private static volatile BdeArVideoRenderer activeRecordingRenderer;
  private volatile Map<String, Object> recordingPreviewFace;
  private volatile long recordingPreviewFaceTime;
  private int analysisFbo, analysisTexture, analysisWidth, analysisHeight;
  private ByteBuffer analysisPixels;
  private int[] analysisColors;
  private long lastAnalysisAttempt;
  private boolean analysisDisabled;
  private long lastFaceLog;
  private boolean faceLogStarted;

  public void setRecordingFaceStream(BdeFaceStream stream) {
    recordingFaceStream = stream;
    if (stream != null) {
      activeRecordingRenderer = this;
    } else {
      recordingPreviewFace = null;
      if (activeRecordingRenderer == this) activeRecordingRenderer = null;
    }
  }

  public void updateRecordingPreviewFace(Face face, int width, int height, long time) {
    if (recordingFaceStream == null) return;
    Map<String, Object> data = new HashMap<>();
    data.put("bdeFace", true);
    data.put("recordingGpuPose", true);
    data.put("width", width);
    data.put("height", height);
    data.put("face", face == null ? null : BdeFaceStream.faceMap(face));
    recordingPreviewFaceTime = time;
    recordingPreviewFace = data;
    final long now = android.os.SystemClock.elapsedRealtime();
    if (!faceLogStarted || now - lastFaceLog >= 1000L) {
      faceLogStarted = true;
      lastFaceLog = now;
      Log.i(TAG, "V4 face=" + (face != null) + " analysis=" + width + "x" + height
          + " latencyMs=" + (now - time) + " maskLoaded=" + (arMaskSelection != null));
    }
  }

  public static Map<String, Object> getRecordingPreviewFace() {
    BdeArVideoRenderer renderer = activeRecordingRenderer;
    if (renderer == null || android.os.SystemClock.elapsedRealtime()
        - renderer.recordingPreviewFaceTime > 750L) return null;
    return renderer.recordingPreviewFace;
  }


  public void setArInputRotation(int value) { arInputRotation = value; }

  private final Object lock = new Object();

  private final Thread.UncaughtExceptionHandler uncaughtExceptionHandler;

  /** Gets surface for input. Blocks until surface is ready. */
  @NonNull
  public Surface getInputSurface() throws InterruptedException {
    synchronized (lock) {
      final long deadline = android.os.SystemClock.elapsedRealtime() + 5000L;
      while (inputSurface == null && startupFailure == null) {
        long remaining = deadline - android.os.SystemClock.elapsedRealtime();
        if (remaining <= 0) throw new IllegalStateException("BDE AR surface timeout");
        lock.wait(remaining);
      }
      if (startupFailure != null) {
        throw new IllegalStateException("BDE AR renderer failed", startupFailure);
      }
    }
    return inputSurface;
  }

  public BdeArVideoRenderer(
      @NonNull Surface outputSurface,
      int recordingWidth,
      int recordingHeight,
      @NonNull Thread.UncaughtExceptionHandler uncaughtExceptionHandler) {
    this.outputSurface = outputSurface;
    this.recordingHeight = recordingHeight;
    this.recordingWidth = recordingWidth;
    this.uncaughtExceptionHandler = uncaughtExceptionHandler;
    startOpenGL();
    Log.d(TAG, "BdeArVideoRenderer setup complete");
  }

  /** Stop rendering and cleanup resources. */
  public void close() {
    setRecordingFaceStream(null);
    Thread worker = thread;
    if (worker == null) return;

    worker.interrupt();

    synchronized (surfaceTextureAvailableFrameLock) {
        surfaceTextureAvailableFrameLock.notifyAll();
    }

    if (Thread.currentThread() == worker) return;

    try {
        worker.join(3000L);

        if (worker.isAlive()) {
            throw new IllegalStateException(
                "BDE AR VIDEO: GL shutdown timeout");
        }
    } catch (InterruptedException e) {
        Thread.currentThread().interrupt();
        throw new IllegalStateException(
            "BDE AR VIDEO: shutdown interrupted", e);
    }
}

private void cleanupOpenGL() {

if (!EGL14.EGL_NO_CONTEXT.equals(
            EGL14.eglGetCurrentContext())) {

GLES20.glDeleteBuffers(2, bufferHandles, 0);
        GLES20.glDeleteTextures(1, textureHandles, 0);
        GLES20.glDeleteProgram(program);
    }

if (display != null &&
            !EGL14.EGL_NO_DISPLAY.equals(display)) {

EGL14.eglMakeCurrent(
            display,
            EGL14.EGL_NO_SURFACE,
            EGL14.EGL_NO_SURFACE,
            EGL14.EGL_NO_CONTEXT
        );

if (surface != null &&
                !EGL14.EGL_NO_SURFACE.equals(surface)) {
            EGL14.eglDestroySurface(display, surface);
        }

if (context != null &&
                !EGL14.EGL_NO_CONTEXT.equals(context)) {
            EGL14.eglDestroyContext(display, context);
        }

EGL14.eglTerminate(display);
    }

EGL14.eglReleaseThread();
}

  /** Configures openGL. Must be called in same thread as draw is called. */
  void configureOpenGL() {
    synchronized (lock) {
      display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY);
      if (display == EGL14.EGL_NO_DISPLAY)
        throw new RuntimeException(
            "eglDisplay == EGL14.EGL_NO_DISPLAY: "
                + GLUtils.getEGLErrorString(EGL14.eglGetError()));

      int[] version = new int[2];
      if (!EGL14.eglInitialize(display, version, 0, version, 1))
        throw new RuntimeException(
            "eglInitialize(): " + GLUtils.getEGLErrorString(EGL14.eglGetError()));

      String eglExtensions = EGL14.eglQueryString(display, EGL14.EGL_EXTENSIONS);
      if (!eglExtensions.contains("EGL_ANDROID_presentation_time"))
        throw new RuntimeException(
            "cannot configure OpenGL. missing EGL_ANDROID_presentation_time");

      int[] attribList;
      if (SdkCapabilityChecker.supportsEglRecordableAndroid()) {
        attribList =
            new int[] {
              EGL14.EGL_RED_SIZE, 8,
              EGL14.EGL_GREEN_SIZE, 8,
              EGL14.EGL_BLUE_SIZE, 8,
              EGL14.EGL_ALPHA_SIZE, 8,
              EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
              EGLExt.EGL_RECORDABLE_ANDROID, 1,
              EGL14.EGL_NONE
            };
      } else {
        attribList =
            new int[] {
              EGL14.EGL_RED_SIZE, 8,
              EGL14.EGL_GREEN_SIZE, 8,
              EGL14.EGL_BLUE_SIZE, 8,
              EGL14.EGL_ALPHA_SIZE, 8,
              EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
              EGL14.EGL_NONE
            };
      }

      EGLConfig[] configs = new EGLConfig[1];
      int[] numConfigs = new int[1];
      if (!EGL14.eglChooseConfig(display, attribList, 0, configs, 0, configs.length, numConfigs, 0))
        throw new RuntimeException(GLUtils.getEGLErrorString(EGL14.eglGetError()));

      int err = EGL14.eglGetError();
      if (err != EGL14.EGL_SUCCESS) throw new RuntimeException(GLUtils.getEGLErrorString(err));

      int[] ctxAttribs = new int[] {EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE};
      context = EGL14.eglCreateContext(display, configs[0], EGL14.EGL_NO_CONTEXT, ctxAttribs, 0);

      err = EGL14.eglGetError();
      if (err != EGL14.EGL_SUCCESS) throw new RuntimeException(GLUtils.getEGLErrorString(err));

      int[] surfaceAttribs = new int[] {EGL14.EGL_NONE};

      surface = EGL14.eglCreateWindowSurface(display, configs[0], outputSurface, surfaceAttribs, 0);

      err = EGL14.eglGetError();
      if (err != EGL14.EGL_SUCCESS) throw new RuntimeException(GLUtils.getEGLErrorString(err));

      if (!EGL14.eglMakeCurrent(display, surface, surface, context))
        throw new RuntimeException(
            "eglMakeCurrent(): " + GLUtils.getEGLErrorString(EGL14.eglGetError()));

      ByteBuffer vertexBuffer = ByteBuffer.allocateDirect(vertices.length * 4);
      vertexBuffer.order(ByteOrder.nativeOrder());
      vertexBuffer.asFloatBuffer().put(vertices);
      vertexBuffer.asFloatBuffer().position(0);

      ByteBuffer indexBuffer = ByteBuffer.allocateDirect(indices.length * 4);
      indexBuffer.order(ByteOrder.nativeOrder());
      indexBuffer.asIntBuffer().put(indices);
      indexBuffer.position(0);

      int vertexShader = loadShader(GLES20.GL_VERTEX_SHADER, vertexShaderCode);
      int fragmentShader = loadShader(GLES20.GL_FRAGMENT_SHADER, fragmentShaderCode);

      program = GLES20.glCreateProgram();

      GLES20.glAttachShader(program, vertexShader);
      GLES20.glAttachShader(program, fragmentShader);
      GLES20.glLinkProgram(program);

      deleteShader(vertexShader);
      deleteShader(fragmentShader);

      vertexHandle = GLES20.glGetAttribLocation(program, "vertexPosition");
      uvsHandle = GLES20.glGetAttribLocation(program, "uvs");
      texMatrixHandle = GLES20.glGetUniformLocation(program, "texMatrix");
      mvpHandle = GLES20.glGetUniformLocation(program, "mvp");

      // Initialize buffers
      GLES20.glGenBuffers(2, bufferHandles, 0);

      GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, bufferHandles[0]);
      GLES20.glBufferData(
          GLES20.GL_ARRAY_BUFFER, vertices.length * 4, vertexBuffer, GLES20.GL_DYNAMIC_DRAW);

      GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, bufferHandles[1]);
      GLES20.glBufferData(
          GLES20.GL_ELEMENT_ARRAY_BUFFER, indices.length * 4, indexBuffer, GLES20.GL_DYNAMIC_DRAW);

      // Init texture that will receive decoded frames
      GLES20.glGenTextures(1, textureHandles, 0);
      GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureHandles[0]);

      inputSurfaceTexture = new SurfaceTexture(getTexId());
      inputSurfaceTexture.setDefaultBufferSize(recordingWidth, recordingHeight);
      surfaceTextureFrameAvailableHandler = new HandlerThread("FrameHandlerThread");
      surfaceTextureFrameAvailableHandler.start();
      inputSurface = new Surface(inputSurfaceTexture);

      inputSurfaceTexture.setOnFrameAvailableListener(
          new SurfaceTexture.OnFrameAvailableListener() {
            @Override
            public void onFrameAvailable(SurfaceTexture surfaceTexture) {
              synchronized (surfaceTextureAvailableFrameLock) {
                if (surfaceTextureFrameAvailable)
                  Log.w(TAG, "Frame available before processing other frames. dropping frames");
                surfaceTextureFrameAvailable = true;
                surfaceTextureAvailableFrameLock.notifyAll();
              }
            }
          },
          new Handler(surfaceTextureFrameAvailableHandler.getLooper()));
      lock.notifyAll();
    }
  }

  /** Starts and configures Video Renderer. */
  private void startOpenGL() {
    Log.d(TAG, "Starting OpenGL Thread");
    thread =
        new Thread() {
          @Override
          public void run() {

            try {
configureOpenGL();
              // Continuously pull frames from input surface texture and use videoRenderer to modify
              // to correct rotation.
              while (!Thread.interrupted()) {

                synchronized (surfaceTextureAvailableFrameLock) {
                  while (!surfaceTextureFrameAvailable) {
                    surfaceTextureAvailableFrameLock.wait(500);
                  }
                  surfaceTextureFrameAvailable = false;
                }

                inputSurfaceTexture.updateTexImage();

                float[] surfaceTextureMatrix = new float[16];
                inputSurfaceTexture.getTransformMatrix(surfaceTextureMatrix);

                draw(recordingWidth, recordingHeight, surfaceTextureMatrix);
              }
           } catch (InterruptedException e) {
    Log.d(TAG, "thread interrupted while waiting for frames");
} catch (RuntimeException | Error failure) {
    synchronized (lock) {
        startupFailure = failure;
        lock.notifyAll();
    }
    throw failure;
} finally {

 try {
        if (!EGL14.EGL_NO_CONTEXT.equals(
                EGL14.eglGetCurrentContext())) {
            releaseAnalysisGpu();
            releaseArGpu();
        }
    } finally {
        if (surfaceTextureFrameAvailableHandler != null) {
            surfaceTextureFrameAvailableHandler.quitSafely();
        }

 if (inputSurface != null) {
            inputSurface.release();
        }
        if (inputSurfaceTexture != null) {
            inputSurfaceTexture.release();
        }

cleanupOpenGL();
    }
}
          }
        };
    thread.setUncaughtExceptionHandler(uncaughtExceptionHandler);
    thread.start();
  }

  public int getTexId() {
    return textureHandles[0];
  }

  @NonNull
  public float[] moveMatrix() {
    float[] m = new float[16];
    Matrix.setIdentityM(m, 0);
    Matrix.rotateM(m, 0, rotation, 0, 0, 1);
    return m;
  }

  public void setRotation(int rotation) {
    this.rotation = rotation;
  }

  private int loadShader(int type, String code) {

    int shader = GLES20.glCreateShader(type);

    GLES20.glShaderSource(shader, code);
    GLES20.glCompileShader(shader);
    return shader;
  }

  private void deleteShader(int shader) {
    GLES20.glDeleteShader(shader);
  }

  private void drawCamera(int viewportWidth, int viewportHeight, @NonNull float[] texMatrix) {

    GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT | GLES20.GL_DEPTH_BUFFER_BIT);
    GLES20.glClearColor(0f, 0f, 0f, 0f);

    GLES20.glViewport(0, 0, viewportWidth, viewportHeight);

    GLES20.glUseProgram(program);
    GLES20.glActiveTexture(GLES20.GL_TEXTURE0);
    GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureHandles[0]);
    GLES20.glUniform1i(GLES20.glGetUniformLocation(program, "texSampler"), 0);

    // Pass transformations to shader
    GLES20.glUniformMatrix4fv(texMatrixHandle, 1, false, texMatrix, 0);
    GLES20.glUniformMatrix4fv(mvpHandle, 1, false, moveMatrix(), 0);

    // Prepare buffers with vertices and indices & draw
    GLES20.glBindBuffer(GLES20.GL_ARRAY_BUFFER, bufferHandles[0]);
    GLES20.glBindBuffer(GLES20.GL_ELEMENT_ARRAY_BUFFER, bufferHandles[1]);

    GLES20.glEnableVertexAttribArray(vertexHandle);
    GLES20.glVertexAttribPointer(vertexHandle, 3, GLES20.GL_FLOAT, false, 4 * 5, 0);

    GLES20.glEnableVertexAttribArray(uvsHandle);
    GLES20.glVertexAttribPointer(uvsHandle, 2, GLES20.GL_FLOAT, false, 4 * 5, 3 * 4);

    GLES20.glDrawElements(GLES20.GL_TRIANGLES, 6, GLES20.GL_UNSIGNED_INT, 0);
    GLES20.glDisableVertexAttribArray(vertexHandle);
    GLES20.glDisableVertexAttribArray(uvsHandle);
  }

  public void draw(int viewportWidth, int viewportHeight, @NonNull float[] texMatrix) {
    sampleRecordingFace(texMatrix);
    drawCamera(viewportWidth, viewportHeight, texMatrix);
    renderArOverlay(viewportWidth, viewportHeight, arInputRotation);

    long frameTime = inputSurfaceTexture.getTimestamp();
    EGLExt.eglPresentationTimeANDROID(display, surface,
        frameTime > 0 ? frameTime : uptimeMillis() * 1000000L);
    if (!EGL14.eglSwapBuffers(display, surface)) {
      Log.w(TAG, "eglSwapBuffers() " + GLUtils.getEGLErrorString(EGL14.eglGetError()));
    }
  }
  // Sample the same camera texture as the encoder, before the mask is drawn.
  // No extra Camera2 output surface is required. Only the GL worker uses this FBO.
  private void initAnalysisGpu() {
    if (analysisFbo != 0) return;
    double scale = Math.min(1.0, 640.0 / Math.max(recordingWidth, recordingHeight));
    analysisWidth = Math.max(2, ((int) Math.round(recordingWidth * scale)) & ~1);
    analysisHeight = Math.max(2, ((int) Math.round(recordingHeight * scale)) & ~1);
    int[] ids = new int[1];
    GLES20.glGenTextures(1, ids, 0);
    analysisTexture = ids[0];
    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, analysisTexture);
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR);
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR);
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE);
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE);
    GLES20.glTexImage2D(GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, analysisWidth,
        analysisHeight, 0, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null);
    GLES20.glGenFramebuffers(1, ids, 0);
    analysisFbo = ids[0];
    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, analysisFbo);
    GLES20.glFramebufferTexture2D(GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0,
        GLES20.GL_TEXTURE_2D, analysisTexture, 0);
    if (GLES20.glCheckFramebufferStatus(GLES20.GL_FRAMEBUFFER) != GLES20.GL_FRAMEBUFFER_COMPLETE)
      throw new IllegalStateException("BDE AR analysis framebuffer incomplete");
    analysisPixels = ByteBuffer.allocateDirect(analysisWidth * analysisHeight * 4)
        .order(ByteOrder.LITTLE_ENDIAN);
    analysisColors = new int[analysisWidth * analysisHeight];
    Log.i(TAG, "BDE AR GPU face analysis " + analysisWidth + "x" + analysisHeight);
  }

  private void sampleRecordingFace(float[] texMatrix) {
    BdeFaceStream stream = recordingFaceStream;
    long now = android.os.SystemClock.elapsedRealtime();
    if (analysisDisabled || stream == null || now - lastAnalysisAttempt < 60L
        || !stream.canAcceptBitmap()) return;
    lastAnalysisAttempt = now;
    try {
      initAnalysisGpu();
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, analysisFbo);
      drawCamera(analysisWidth, analysisHeight, texMatrix);
      analysisPixels.clear();
      GLES20.glReadPixels(0, 0, analysisWidth, analysisHeight, GLES20.GL_RGBA,
          GLES20.GL_UNSIGNED_BYTE, analysisPixels);
      int error = GLES20.glGetError();
      if (error != GLES20.GL_NO_ERROR) throw new IllegalStateException("GPU read error " + error);
      analysisPixels.position(0);
      // Read packed RGBA in bulk; flip rows and convert ABGR to Android ARGB.
      // This avoids four individual direct-buffer reads per pixel.
      analysisPixels.asIntBuffer().get(analysisColors);
      for (int y = 0; y < analysisHeight / 2; y++) {
        final int top = y * analysisWidth;
        final int bottom = (analysisHeight - 1 - y) * analysisWidth;
        for (int x = 0; x < analysisWidth; x++) {
          final int a = analysisColors[top + x];
          final int b = analysisColors[bottom + x];
          analysisColors[top + x] = rgbaToArgb(b);
          analysisColors[bottom + x] = rgbaToArgb(a);
        }
      }
      stream.offerBitmap(android.graphics.Bitmap.createBitmap(analysisColors,
          analysisWidth, analysisHeight, android.graphics.Bitmap.Config.ARGB_8888));
    } catch (RuntimeException e) {
      analysisDisabled = true;
      clearArFacePose();
      Log.e(TAG, "BDE AR GPU face analysis failed", e);
    } finally {
      GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0);
      GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, 0);
    }
  }

  private static int rgbaToArgb(int value) {
    return 0xff000000 | ((value & 0xff) << 16)
        | (value & 0xff00) | ((value >>> 16) & 0xff);
  }

  private void releaseAnalysisGpu() {
    if (analysisFbo != 0) GLES20.glDeleteFramebuffers(1, new int[]{analysisFbo}, 0);
    if (analysisTexture != 0) GLES20.glDeleteTextures(1, new int[]{analysisTexture}, 0);
    analysisFbo = analysisTexture = 0;
    analysisPixels = null;
    analysisColors = null;
  }

private static float[] maskFit(String maskId) {
    switch (maskId) {
        case "rabbit":
        case "rabbitPink":
            return new float[]{1.17f, 1.49f, 0.68f};

 case "rabbitFull":
            return new float[]{1.24f, 1.52f, 0.70f};

case "cat":
            return new float[]{1.20f, 1.29f, 0.59f};

case "catLuxury":
            return new float[]{1.24f, 1.53f, 0.58f};

 case "devil":
            return new float[]{1.35f, 1.45f, 0.62f};

case "angel":
            return new float[]{1.27f, 1.32f, 0.58f};


case "fullMask":
            return new float[]{1.30f, 1.54f, 0.67f};

default:
            return null;
    }
}
private static android.graphics.RectF maskPlacement(
        String maskId,
        int maskWidth,
        int maskHeight,
        float eyeX,
        float eyeY,
        float faceWidth,
        float faceHeight,
        float angle,
        Float noseX,
        Float noseY) {

 if (maskWidth <= 0 || maskHeight <= 0 ||
        faceWidth <= 0 || faceHeight <= 0) {
        return null;
    }

float scale, mw, mh, left, top;

if ("bunnyEars".equals(maskId)) {
        scale = Math.min(
            faceWidth / maskWidth,
            faceHeight / maskHeight
        );


 mw = maskWidth * scale;
        mh = maskHeight * scale;

 left = eyeX - mw / 2f;
        top = eyeY - faceHeight * 1.12f
            + (faceHeight - mh) / 2f;

 } else if ("bunnyMuzzle".equals(maskId)) {
        double radians = Math.toRadians(angle);
        float distance = faceHeight * 0.30f;

 float nx = noseX != null ? noseX :
            eyeX - (float) Math.sin(radians) * distance;

 float ny = noseY != null ? noseY :
            eyeY + (float) Math.cos(radians) * distance;

float boxHeight = faceHeight * 0.40f;

scale = Math.min(
            faceWidth / maskWidth,
            boxHeight / maskHeight
        );


mw = maskWidth * scale;
        mh = maskHeight * scale;

 left = nx - mw / 2f;
        top = ny - faceHeight * 0.14f
            + (boxHeight - mh) / 2f;

 } else {
        float[] fit = maskFit(maskId);
        if (fit == null) return null;

scale = Math.min(
            faceWidth * fit[0] / maskWidth,
            faceHeight * fit[1] / maskHeight
        );

 mw = maskWidth * scale;
        mh = maskHeight * scale;


 left = eyeX - mw / 2f;
        top = eyeY - mh * fit[2];
    }

 return new android.graphics.RectF(
        left, top, left + mw, top + mh
    );
}
private static float[] maskQuad(
        android.graphics.RectF rect,
        float pivotX,
        float pivotY,
        float angle,
        int width,
        int height,
        int rotation) {

if (rect == null || width <= 0 || height <= 0) {
        return null;
    }

android.graphics.Matrix transform =
        new android.graphics.Matrix();

 switch (rotation) {
        case 90:
            transform.setRotate(90f);
            transform.postTranslate(height, 0f);
            break;

case 180:
            transform.setRotate(180f);
            transform.postTranslate(width, height);
            break;

 case 270:
            transform.setRotate(270f);
            transform.postTranslate(0f, width);
            break;
}

android.graphics.Matrix inverse =
        new android.graphics.Matrix();

 if (!transform.invert(inverse)) {
        return null;
    }

 android.graphics.Matrix draw =
        new android.graphics.Matrix();

draw.setRotate(angle, pivotX, pivotY);
    draw.postConcat(inverse);

 float[] points = {
        rect.left, rect.top,
        rect.right, rect.top,
        rect.left, rect.bottom,
        rect.right, rect.bottom
    };


draw.mapPoints(points);

 for (int i = 0; i < 4; i++) {
        points[i * 2] =
            2f * points[i * 2] / width - 1f;


points[i * 2 + 1] =
            1f - 2f * points[i * 2 + 1] / height;
    }

return points;
}
private static android.graphics.Bitmap loadMask(
        android.content.Context context,
        String maskId) {


if (context == null || maskId == null) {
        return null;
    }

String file;

switch (maskId) {
        case "bunnyEars":
            file = "bunny_ears.png";
            break;

case "bunnyMuzzle":
        case "rabbit":
        case "rabbitPink":
        case "rabbitFull":
        case "cat":
        case "catLuxury":
        case "devil":
        case "angel":
        case "fullMask":
            file = maskId + ".png";
            break;

default:
            return null;
    }

try (java.io.InputStream input =
            context.getAssets().open("bde_masks/" + file)) {

android.graphics.BitmapFactory.Options options =
            new android.graphics.BitmapFactory.Options();

options.inPreferredConfig =
            android.graphics.Bitmap.Config.ARGB_8888;

 return android.graphics.BitmapFactory
            .decodeStream(input, null, options);

 } catch (Exception e) {
        Log.e(TAG, "AR mask loading failed: " + maskId, e);
        return null;
    }
}
// BDE AR VIDEO - GPU resources
private int arMaskTexture = 0;
private int arMaskProgram = 0;

private int arPositionLoc = -1;
private int arUvLoc = -1;
private int arSamplerLoc = -1;

private android.graphics.Bitmap arUploadedMask;

private final java.nio.FloatBuffer arVertices =
    java.nio.ByteBuffer.allocateDirect(16 * 4)
        .order(java.nio.ByteOrder.nativeOrder())
        .asFloatBuffer();

private volatile String arSelectedMask = "";

private static final String AR_VERTEX_SHADER =
    "attribute vec2 aPos;" +
    "attribute vec2 aUv;" +
    "varying vec2 vUv;" +
    "void main() {" +
    " gl_Position = vec4(aPos, 0.0, 1.0);" +
    " vUv = aUv;" +
    "}";

private static final String AR_FRAGMENT_SHADER =
    "precision mediump float;" +
    "uniform sampler2D uMask;" +
    "varying vec2 vUv;" +
    "void main() {" +
    " gl_FragColor = texture2D(uMask, vUv);" +
    "}";
private static int compileArShader(
        int type, String source) {

int shader = android.opengl.GLES20
        .glCreateShader(type);

if (shader == 0) {
        throw new IllegalStateException(
            "Cannot create AR shader");
    }

android.opengl.GLES20.glShaderSource(
        shader, source);

android.opengl.GLES20.glCompileShader(shader);

 int[] status = new int[1];

android.opengl.GLES20.glGetShaderiv(
        shader,
        android.opengl.GLES20.GL_COMPILE_STATUS,
        status,
        0
    );

 if (status[0] == 0) {
        String error = android.opengl.GLES20
            .glGetShaderInfoLog(shader);

android.opengl.GLES20.glDeleteShader(shader);


throw new IllegalStateException(
            "AR shader error: " + error);
    }

 return shader;
}

private void initArGpu() {
    if (arMaskProgram != 0) return;

 int vs = compileArShader(
        android.opengl.GLES20.GL_VERTEX_SHADER,
        AR_VERTEX_SHADER
    );

 int fs = 0;
    int program = 0;
    int[] textures = new int[1];

try {
        fs = compileArShader(
            android.opengl.GLES20.GL_FRAGMENT_SHADER,
            AR_FRAGMENT_SHADER
        );

program = android.opengl.GLES20.glCreateProgram();

 if (program == 0) {
            throw new IllegalStateException(
                "Cannot create AR program");
        }

android.opengl.GLES20.glAttachShader(program, vs);
        android.opengl.GLES20.glAttachShader(program, fs);
        android.opengl.GLES20.glLinkProgram(program);

int[] status = new int[1];

android.opengl.GLES20.glGetProgramiv(
            program,
            android.opengl.GLES20.GL_LINK_STATUS,
            status, 0
        );

 if (status[0] == 0) {
            throw new IllegalStateException(
                android.opengl.GLES20
                    .glGetProgramInfoLog(program));
        }

 arPositionLoc = android.opengl.GLES20
            .glGetAttribLocation(program, "aPos");

arUvLoc = android.opengl.GLES20
            .glGetAttribLocation(program, "aUv");

arSamplerLoc = android.opengl.GLES20
            .glGetUniformLocation(program, "uMask");


 if (arPositionLoc < 0 ||
            arUvLoc < 0 || arSamplerLoc < 0) {
            throw new IllegalStateException(
                "Invalid AR shader locations");
        }

android.opengl.GLES20.glGenTextures(
            1, textures, 0);

 if (textures[0] == 0) {
            throw new IllegalStateException(
                "Cannot create AR texture");
        }

arMaskTexture = textures[0];
        arMaskProgram = program;

 } catch (RuntimeException e) {
        if (program != 0) {
            android.opengl.GLES20.glDeleteProgram(program);
        }

if (textures[0] != 0) {
            android.opengl.GLES20.glDeleteTextures(
                1, textures, 0);
        }

throw e;

} finally {
        android.opengl.GLES20.glDeleteShader(vs);


 if (fs != 0) {
            android.opengl.GLES20.glDeleteShader(fs);
        }
    }
}
private void uploadArMask(
        android.graphics.Bitmap mask) {

 if (mask == null || mask.isRecycled()) {
        return;
    }

initArGpu();

android.opengl.GLES20.glActiveTexture(
        android.opengl.GLES20.GL_TEXTURE0);

android.opengl.GLES20.glBindTexture(
        android.opengl.GLES20.GL_TEXTURE_2D,
        arMaskTexture);

android.opengl.GLES20.glTexParameteri(
        android.opengl.GLES20.GL_TEXTURE_2D,
        android.opengl.GLES20.GL_TEXTURE_MIN_FILTER,
        android.opengl.GLES20.GL_LINEAR);

android.opengl.GLES20.glTexParameteri(
        android.opengl.GLES20.GL_TEXTURE_2D,
        android.opengl.GLES20.GL_TEXTURE_MAG_FILTER,
        android.opengl.GLES20.GL_LINEAR);

android.opengl.GLES20.glTexParameteri(
        android.opengl.GLES20.GL_TEXTURE_2D,
        android.opengl.GLES20.GL_TEXTURE_WRAP_S,
        android.opengl.GLES20.GL_CLAMP_TO_EDGE);

android.opengl.GLES20.glTexParameteri(
        android.opengl.GLES20.GL_TEXTURE_2D,
        android.opengl.GLES20.GL_TEXTURE_WRAP_T,
        android.opengl.GLES20.GL_CLAMP_TO_EDGE);

if (arUploadedMask != mask) {
        android.opengl.GLUtils.texImage2D(
            android.opengl.GLES20.GL_TEXTURE_2D,
            0, mask, 0);

int error = android.opengl.GLES20.glGetError();

if (error != android.opengl.GLES20.GL_NO_ERROR) {
            arUploadedMask = null;
            throw new IllegalStateException(
                "AR texture error: " + error);
        }

arUploadedMask = mask;
    }
}

private void drawArMask(
        android.graphics.Bitmap mask,
        float[] xy) {

 if (mask == null || mask.isRecycled()
            || xy == null || xy.length != 8) {
        return;
    }

uploadArMask(mask);

arVertices.clear();

for (int i = 0; i < 4; i++) {
        arVertices.put(xy[i * 2]);
        arVertices.put(xy[i * 2 + 1]);

arVertices.put(i % 2 == 0 ? 0f : 1f);
        arVertices.put(i < 2 ? 0f : 1f);
    }

android.opengl.GLES20.glUseProgram(arMaskProgram);

android.opengl.GLES20.glUniform1i(arSamplerLoc, 0);

android.opengl.GLES20.glEnable(
        android.opengl.GLES20.GL_BLEND);

android.opengl.GLES20.glBlendFunc(
        mask.isPremultiplied()
            ? android.opengl.GLES20.GL_ONE
            : android.opengl.GLES20.GL_SRC_ALPHA,
        android.opengl.GLES20.GL_ONE_MINUS_SRC_ALPHA);

android.opengl.GLES20.glBindBuffer(
        android.opengl.GLES20.GL_ARRAY_BUFFER, 0);

arVertices.position(0);

android.opengl.GLES20.glVertexAttribPointer(
        arPositionLoc, 2,
        android.opengl.GLES20.GL_FLOAT,
        false, 16, arVertices);

arVertices.position(2);

android.opengl.GLES20.glVertexAttribPointer(
        arUvLoc, 2,
        android.opengl.GLES20.GL_FLOAT,
        false, 16, arVertices);

android.opengl.GLES20.glEnableVertexAttribArray(
        arPositionLoc);

android.opengl.GLES20.glEnableVertexAttribArray(
        arUvLoc);

try {
        android.opengl.GLES20.glDrawArrays(
            android.opengl.GLES20.GL_TRIANGLE_STRIP,
            0, 4);

 } finally {
        android.opengl.GLES20.glDisableVertexAttribArray(
            arPositionLoc);

android.opengl.GLES20.glDisableVertexAttribArray(
            arUvLoc);

android.opengl.GLES20.glDisable(
            android.opengl.GLES20.GL_BLEND);

android.opengl.GLES20.glBindTexture(
            android.opengl.GLES20.GL_TEXTURE_2D, 0);
    }
}

private void releaseArGpu() {

if (arMaskTexture != 0) {
        android.opengl.GLES20.glDeleteTextures(
            1,
            new int[]{arMaskTexture},
            0
        );

 arMaskTexture = 0;
    }

if (arMaskProgram != 0) {
        android.opengl.GLES20.glDeleteProgram(
            arMaskProgram
        );

arMaskProgram = 0;
    }

arUploadedMask = null;

arPositionLoc = -1;
    arUvLoc = -1;
    arSamplerLoc = -1;
}

public static final class ArFacePose {

public final float eyeX;
    public final float eyeY;
    public final float faceWidth;
    public final float faceHeight;
    public final float angle;

public final Float noseX;
    public final Float noseY;

public final int sourceWidth;
    public final int sourceHeight;
    public final int rotation;

public final long capturedAt;

public ArFacePose(
            float eyeX,
            float eyeY,
            float faceWidth,
            float faceHeight,
            float angle,
            Float noseX,
            Float noseY,
            int sourceWidth,
            int sourceHeight,
            int rotation,
            long capturedAt) {

this.eyeX = eyeX;
        this.eyeY = eyeY;
        this.faceWidth = faceWidth;
        this.faceHeight = faceHeight;
        this.angle = angle;

this.noseX = noseX;
        this.noseY = noseY;

this.sourceWidth = sourceWidth;
        this.sourceHeight = sourceHeight;
        this.rotation = rotation;

this.capturedAt = capturedAt;
    }
}

private volatile ArFacePose arFacePose;

public void updateArFacePose(ArFacePose pose) {
    arFacePose = pose;
}

public void clearArFacePose() {
    arFacePose = null;
}

private static final class ArMaskSelection {

final String id;
    final android.graphics.Bitmap bitmap;

ArMaskSelection(
            String id,
            android.graphics.Bitmap bitmap) {

this.id = id;
        this.bitmap = bitmap;
    }
}

private volatile ArMaskSelection arMaskSelection;

public synchronized void setArMask(
        android.content.Context context,
        String maskId) {

if (maskId == null ||
        maskId.isEmpty() ||
        "none".equals(maskId)) {

arMaskSelection = null;
        return;
    }

ArMaskSelection current = arMaskSelection;

 if (current != null &&
        maskId.equals(current.id)) {
        return;
    }

android.graphics.Bitmap bitmap =
        loadMask(context, maskId);

arMaskSelection = bitmap != null
        ? new ArMaskSelection(maskId, bitmap)
        : null;
    Log.i(TAG, "V3 mask=" + maskId + " loaded=" + (bitmap != null));
}

public synchronized void clearArMask() {
    arMaskSelection = null;
}

private void renderArOverlay(
        int width, int height, int rotation) {

ArMaskSelection selection = arMaskSelection;
    ArFacePose pose = arFacePose;

if (selection == null || pose == null) {
        return;
    }

long age = android.os.SystemClock
        .elapsedRealtime() - pose.capturedAt;

if (age < 0 || age > 750L) {
        return;
    }

if (pose.sourceWidth != width ||
        pose.sourceHeight != height ||
        pose.rotation != rotation) {
        return;
    }

android.graphics.Bitmap mask = selection.bitmap;

android.graphics.RectF rect = maskPlacement(
        selection.id,
        mask.getWidth(),
        mask.getHeight(),
        pose.eyeX,
        pose.eyeY,
        pose.faceWidth,
        pose.faceHeight,
        pose.angle,
        pose.noseX,
        pose.noseY
    );

float pivotX = pose.eyeX;
    float pivotY = pose.eyeY;

if ("bunnyMuzzle".equals(selection.id)) {
        double radians = Math.toRadians(pose.angle);
        float distance = pose.faceHeight * 0.30f;

pivotX = pose.noseX != null
            ? pose.noseX
            : pose.eyeX -
                (float) Math.sin(radians) * distance;

pivotY = pose.noseY != null
            ? pose.noseY
            : pose.eyeY +
                (float) Math.cos(radians) * distance;
    }

float[] xy = maskQuad(
        rect,
        pivotX,
        pivotY,
        pose.angle,
        width,
        height,
        rotation
    );

drawArMask(mask, xy);
}
}
