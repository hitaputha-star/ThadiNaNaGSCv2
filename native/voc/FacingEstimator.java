package local.djiunchained.voc;

/**
 * Works out which way a person faces, from MediaPipe pose landmarks (33-point BlazePose layout).
 * Pure Java (no Android classes) so it can be unit-tested on a PC.
 *
 * Label meanings (all as seen in the camera image):
 *   FRONT   = the person faces the camera        BACK = the person's back is to the camera
 *   SIDE-R  = the person faces the right of the image, SIDE-L = faces the left of the image
 *   FRONT-R/FRONT-L/BACK-R/BACK-L = in between; "?" = not enough reliable landmarks.
 */
final class FacingEstimator {
    static final int NOSE = 0, L_EYE = 2, R_EYE = 5, L_EAR = 7, R_EAR = 8, L_SH = 11, R_SH = 12, L_HIP = 23, R_HIP = 24;
    /** shoulder width / shoulder-to-hip length when the person is exactly front or back on (approximate, tune in the field) */
    static final float FRONTAL_RATIO = 0.85f;

    static final class Result {
        String label = "?";
        float angle = -1f;        // 0 = front/back on, 90 = pure side view
        boolean ok = false;
    }

    /** xs, ys = normalised landmark positions inside the image (0..1), vis = visibility 0..1; imgW, imgH in pixels. */
    static Result estimate(float[] xs, float[] ys, float[] vis, float imgW, float imgH) {
        Result r = new Result();
        if (xs == null || xs.length < 25) return r;
        if (vis[L_SH] < 0.5f || vis[R_SH] < 0.5f) return r;
        boolean lh = vis[L_HIP] >= 0.4f, rh = vis[R_HIP] >= 0.4f;
        if (!lh && !rh) return r;

        float lsx = xs[L_SH] * imgW, lsy = ys[L_SH] * imgH, rsx = xs[R_SH] * imgW, rsy = ys[R_SH] * imgH;
        float msx = (lsx + rsx) / 2f, msy = (lsy + rsy) / 2f;
        float hx, hy;
        if (lh && rh) { hx = (xs[L_HIP] + xs[R_HIP]) / 2f * imgW; hy = (ys[L_HIP] + ys[R_HIP]) / 2f * imgH; }
        else if (lh) { hx = xs[L_HIP] * imgW; hy = ys[L_HIP] * imgH; msx = lsx; msy = lsy; }
        else { hx = xs[R_HIP] * imgW; hy = ys[R_HIP] * imgH; msx = rsx; msy = rsy; }
        float torso = (float) Math.hypot(hx - msx, hy - msy);
        if (torso < 8f) return r;

        float dx = lsx - rsx;                       // >0 : the person's left shoulder is on the right of the image = facing the camera
        float ratio = Math.abs(dx) / torso;
        float c = Math.min(1f, ratio / FRONTAL_RATIO);
        float ang = (float) Math.toDegrees(Math.acos(c));
        boolean front = dx > 0;

        // which side of the image the nose points to (only when the nose is visible)
        int side = 0;
        float mx = (lsx + rsx) / 2f;
        if (vis[NOSE] >= 0.5f) {
            float off = xs[NOSE] * imgW - mx;
            if (Math.abs(off) > 0.05f * torso) side = off > 0 ? 1 : -1;
        }

        String lab;
        if (ang < 35f) lab = front ? "FRONT" : "BACK";
        else if (ang <= 60f) lab = (front ? "FRONT" : "BACK") + (side > 0 ? "-R" : side < 0 ? "-L" : "~");
        else lab = side > 0 ? "SIDE-R" : side < 0 ? "SIDE-L" : "SIDE";
        r.label = lab; r.angle = ang; r.ok = true;
        return r;
    }
}
