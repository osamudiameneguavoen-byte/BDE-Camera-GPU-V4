package io.flutter.plugins.camera.media;

import android.graphics.ImageFormat;
import android.graphics.PointF;
import android.graphics.Rect;
import android.media.Image;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.util.Log;
import com.google.mlkit.vision.common.InputImage;
import com.google.mlkit.vision.face.Face;
import com.google.mlkit.vision.face.FaceDetection;
import com.google.mlkit.vision.face.FaceDetector;
import com.google.mlkit.vision.face.FaceDetectorOptions;
import com.google.mlkit.vision.face.FaceLandmark;
import io.flutter.plugin.common.EventChannel;
import java.nio.ByteBuffer;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Opt-in BDE preview-only analysis. Never keeps a camera Image across an asynchronous task. */
public final class BdeFaceStream {
  private static final String TAG = "BDE_CAMERA_NATIVE";
  private static final long INTERVAL_MS = 60;
  private final EventChannel.EventSink sink;
  public interface PoseListener {
    void onPose(Face face, int width, int height, long capturedAt);
  }
  private final PoseListener poseListener;
  private final int inputRotation;
  private final Handler main = new Handler(Looper.getMainLooper());
  private final FaceDetector detector;
  private volatile boolean active = true;
  private boolean busy;
  private boolean detectorClosed;
  private long lastStart = -INTERVAL_MS;
  private int samples;
  private int received, skipped, completed;
  private long statsStart = SystemClock.elapsedRealtime();

  public BdeFaceStream(EventChannel.EventSink sink) {
    this(sink, null, 270);
  }

  public BdeFaceStream(PoseListener listener, int rotation) {
    this(null, listener, rotation);
  }

  private BdeFaceStream(EventChannel.EventSink sink, PoseListener listener, int rotation) {
    this.sink = sink;
    this.poseListener = listener;
    this.inputRotation = rotation;
    detector = FaceDetection.getClient(new FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
        .setContourMode(FaceDetectorOptions.CONTOUR_MODE_NONE)
        .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
        .enableTracking().build());
    Log.i(TAG, "NATIVE_ON intervalMs=" + INTERVAL_MS);
  }

  /** Takes ownership of image and always closes it before returning. */
  public synchronized void offer(Image image) {
    final long start = SystemClock.elapsedRealtime();
    received++;
    if (!active || busy || start - lastStart < INTERVAL_MS) {
      skipped++;
      image.close();
      stats(start);
      return;
    }
    busy = true;
    lastStart = start;
    final Packed packed;
    try {
      packed = pack(image);
    } catch (RuntimeException e) {
      busy = false;
      fail(e);
      return;
    } finally {
      image.close();
    }
    final long prep = SystemClock.elapsedRealtime() - start;
    try {
      // Keep the existing BDE front/portrait calibration (270 degrees) in V1.
      InputImage input = InputImage.fromByteArray(packed.bytes, packed.width, packed.height,
          inputRotation, InputImage.IMAGE_FORMAT_NV21);
      detector.process(input).addOnCompleteListener(Runnable::run, task -> {
        synchronized (BdeFaceStream.this) {
          busy = false;
          if (!active) {
            closeDetectorIfIdle();
            return;
          }
          if (!task.isSuccessful()) {
            fail(task.getException());
            return;
          }
          try {
            long total = SystemClock.elapsedRealtime() - start;
            List<Face> faces = task.getResult();
            if (poseListener != null) {
              boolean swap = inputRotation == 90 || inputRotation == 270;
              poseListener.onPose(faces.isEmpty() ? null : faces.get(0),
                  swap ? packed.height : packed.width,
                  swap ? packed.width : packed.height, start);
              completed++;
              stats(SystemClock.elapsedRealtime());
              return;
            }
            Map<String, Object> event = new HashMap<>();
            event.put("bdeFace", true);
            event.put("width", packed.height); // Rotated image dimensions, as in Dart V1.
            event.put("height", packed.width);
            event.put("face", faces.isEmpty() ? null : faceMap(faces.get(0)));
            completed++;
            if (++samples % 10 == 0) {
              Log.i(TAG, "PERF source=" + packed.sourceWidth + "x" + packed.sourceHeight
                  + " analysis=" + packed.width + "x" + packed.height + " prepMs=" + prep
                  + " detectMs=" + (total - prep) + " totalMs=" + total + " faces=" + faces.size());
            }
            stats(SystemClock.elapsedRealtime());
            main.post(() -> { if (active) sink.success(event); });
          } catch (RuntimeException e) {
            fail(e);
          }
        }
      });
    } catch (RuntimeException e) {
      busy = false;
      fail(e);
    }
  }

  /** GPU path: at most one bitmap in flight. The caller transfers bitmap ownership. */
  public synchronized boolean canAcceptBitmap() {
    return active && !busy && SystemClock.elapsedRealtime() - lastStart >= INTERVAL_MS;
  }

  public synchronized void offerBitmap(android.graphics.Bitmap bitmap) {
    final long start = SystemClock.elapsedRealtime();
    if (!active || busy || start - lastStart < INTERVAL_MS) {
      bitmap.recycle();
      return;
    }
    busy = true;
    lastStart = start;
    received++;
    final int width = bitmap.getWidth(), height = bitmap.getHeight();
    final boolean swap = inputRotation == 90 || inputRotation == 270;
    try {
      InputImage input = InputImage.fromBitmap(bitmap, inputRotation);
      detector.process(input).addOnCompleteListener(Runnable::run, task -> {
        synchronized (BdeFaceStream.this) {
          busy = false;
          bitmap.recycle();
          if (!active) { closeDetectorIfIdle(); return; }
          if (!task.isSuccessful()) { fail(task.getException()); return; }
          try {
            List<Face> faces = task.getResult();
            if (poseListener != null) poseListener.onPose(
                faces.isEmpty() ? null : faces.get(0),
                swap ? height : width, swap ? width : height, start);
            completed++;
            stats(SystemClock.elapsedRealtime());
          } catch (RuntimeException e) { fail(e); }
        }
      });
    } catch (RuntimeException e) {
      busy = false;
      if (!bitmap.isRecycled()) bitmap.recycle();
      fail(e);
    }
  }

  private void stats(long now) {
    long elapsed = now - statsStart;
    if (elapsed < 3000) return;
    Log.i(TAG, "STATS inputFPS=" + (received * 1000.0 / elapsed)
        + " analysisFPS=" + (completed * 1000.0 / elapsed) + " skipped=" + skipped);
    received = skipped = completed = 0;
    statsStart = now;
  }

  public static Map<String, Object> faceMap(Face face) {
    Map<String, Object> result = new HashMap<>();
    Rect r = face.getBoundingBox();
    result.put("left", r.left);
    result.put("top", r.top);
    result.put("right", r.right);
    result.put("bottom", r.bottom);
    putLandmark(result, "leftEye", face.getLandmark(FaceLandmark.LEFT_EYE));
    putLandmark(result, "rightEye", face.getLandmark(FaceLandmark.RIGHT_EYE));
    putLandmark(result, "noseBase", face.getLandmark(FaceLandmark.NOSE_BASE));
    return result;
  }

  private static void putLandmark(Map<String, Object> result, String key, FaceLandmark landmark) {
    if (landmark == null) return;
    PointF p = landmark.getPosition();
    result.put(key, java.util.Arrays.asList((double) p.x, (double) p.y));
  }

  private void fail(Exception e) {
    Log.w(TAG, "NATIVE_ERROR", e);
    Map<String, Object> event = new HashMap<>();
    event.put("bdeFace", true);
    event.put("error", e == null ? "ML Kit error" : e.toString());
    // Only send the error once. The Flutter controller switches back to legacy streaming.
    if (active) {
      active = false;
      if (sink != null) main.post(() -> sink.success(event));
      if (poseListener != null) poseListener.onPose(null, 0, 0, SystemClock.elapsedRealtime());
    }
    closeDetectorIfIdle();
  }

  public synchronized void close() {
    active = false;
    closeDetectorIfIdle();
  }

  private void closeDetectorIfIdle() {
    if (!active && !busy && !detectorClosed) {
      detectorClosed = true;
      detector.close();
      Log.i(TAG, "NATIVE_OFF");
    }
  }

  static final class Packed {
    final byte[] bytes;
    final int width, height, sourceWidth, sourceHeight;
    Packed(byte[] bytes, int width, int height, int sw, int sh) {
      this.bytes = bytes; this.width = width; this.height = height;
      this.sourceWidth = sw; this.sourceHeight = sh;
    }
  }

  static Packed pack(Image image) {
    int sw = image.getWidth(), sh = image.getHeight();
    if (image.getFormat() != ImageFormat.YUV_420_888 || sw % 2 != 0 || sh % 2 != 0
        || image.getPlanes().length != 3) {
      throw new IllegalArgumentException("Unsupported camera frame format");
    }
    Rect crop = image.getCropRect();
    if (crop.left != 0 || crop.top != 0 || crop.width() != sw || crop.height() != sh) {
      throw new IllegalArgumentException("Unsupported camera crop");
    }
    int factor = sw % 4 == 0 && sh % 4 == 0 && Math.min(sw, sh) >= 720
        && Math.max(sw, sh) >= 960 ? 2 : 1;
    int w = sw / factor, h = sh / factor;
    Image.Plane[] planes = image.getPlanes();
    byte[] out = new byte[w * h * 3 / 2];
    ByteBuffer y = planes[0].getBuffer().duplicate();
    ByteBuffer u = planes[1].getBuffer().duplicate();
    ByteBuffer v = planes[2].getBuffer().duplicate();
    int ys = planes[0].getRowStride(), yp = planes[0].getPixelStride();
    int us = planes[1].getRowStride(), up = planes[1].getPixelStride();
    int vs = planes[2].getRowStride(), vp = planes[2].getPixelStride();
    int y0 = y.position(), u0 = u.position(), v0 = v.position();
       int dst = 0;
    byte[] yr = new byte[(w * factor - 1) * yp + 1];
    byte[] yr2 = factor == 2 ? new byte[yr.length] : null;

    for (int row = 0; row < h; row++) {
      int base = y0 + row * factor * ys;
      y.position(base);
      y.get(yr);

      if (factor == 2) {
        y.position(base + ys);
        y.get(yr2);

        for (int col = 0; col < w; col++) {
          int p = col * 2 * yp;
          out[dst++] = (byte)(((yr[p] & 255)
              + (yr[p + yp] & 255)
              + (yr2[p] & 255)
              + (yr2[p + yp] & 255)) / 4);
        }
      } else if (yp == 1) {
        System.arraycopy(yr, 0, out, dst, w);
        dst += w;
      } else {
        for (int col = 0; col < w; col++) {
          out[dst++] = yr[col * yp];
        }
      }
    }

    byte[] ur = new byte[(w / 2 - 1) * factor * up + 1];
    byte[] vr = new byte[(w / 2 - 1) * factor * vp + 1];

    for (int row = 0; row < h / 2; row++) {
      u.position(u0 + row * factor * us);
      v.position(v0 + row * factor * vs);
      u.get(ur);
      v.get(vr);

      for (int col = 0; col < w / 2; col++) {
        out[dst++] = vr[col * factor * vp];
        out[dst++] = ur[col * factor * up];
      }
    }
 return new Packed(out, w, h, sw, sh);
  }
}
