package local.djiunchained.voc;

import android.content.Context;
import android.graphics.Bitmap;

import com.google.mediapipe.framework.image.BitmapImageBuilder;
import com.google.mediapipe.framework.image.MPImage;
import com.google.mediapipe.tasks.components.containers.NormalizedLandmark;
import com.google.mediapipe.tasks.core.BaseOptions;
import com.google.mediapipe.tasks.vision.core.RunningMode;
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarker;
import com.google.mediapipe.tasks.vision.poselandmarker.PoseLandmarkerResult;

import java.util.List;

/** MediaPipe Pose Landmarker (BlazePose) on a cropped picture of the tracked person. */
final class PoseEstimator {
    static final String MODEL = "pose_landmarker.task";
    volatile boolean ready = false;
    volatile String error = "";
    private PoseLandmarker landmarker;

    PoseEstimator(Context ctx) {
        try {
            PoseLandmarker.PoseLandmarkerOptions opt = PoseLandmarker.PoseLandmarkerOptions.builder()
                    .setBaseOptions(BaseOptions.builder().setModelAssetPath(MODEL).build())
                    .setRunningMode(RunningMode.IMAGE)
                    .setNumPoses(1)
                    .setMinPoseDetectionConfidence(0.4f)
                    .setMinPosePresenceConfidence(0.4f)
                    .setMinTrackingConfidence(0.4f)
                    .build();
            landmarker = PoseLandmarker.createFromOptions(ctx, opt);
            ready = true;
        } catch (Throwable t) {
            error = "Pose model unavailable: " + t.getMessage();
        }
    }

    /** bmp = ARGB_8888 crop of the person. Returns null when no person/pose was found. */
    FacingEstimator.Result estimate(Bitmap bmp) {
        if (!ready) return null;
        try {
            MPImage img = new BitmapImageBuilder(bmp).build();
            PoseLandmarkerResult res = landmarker.detect(img);
            if (res.landmarks() == null || res.landmarks().isEmpty()) return null;
            List<NormalizedLandmark> L = res.landmarks().get(0);
            int n = L.size();
            float[] xs = new float[n], ys = new float[n], vis = new float[n];
            for (int i = 0; i < n; i++) {
                NormalizedLandmark p = L.get(i);
                xs[i] = p.x(); ys[i] = p.y();
                vis[i] = p.visibility().isPresent() ? p.visibility().get() : 0f;
            }
            return FacingEstimator.estimate(xs, ys, vis, bmp.getWidth(), bmp.getHeight());
        } catch (Throwable t) {
            error = "pose: " + t.getMessage();
            return null;
        }
    }

    void close() {
        ready = false;
        try { if (landmarker != null) landmarker.close(); } catch (Throwable ignored) { }
        landmarker = null;
    }
}
