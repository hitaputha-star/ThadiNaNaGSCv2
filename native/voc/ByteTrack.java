package local.djiunchained.voc;

import java.util.ArrayList;
import java.util.List;

/**
 * ByteTrack multi-object tracker (pure Java): constant-velocity Kalman filter per object + two-stage IoU matching
 * (high-score detections first, then low-score detections for tracks that are still unmatched). Every object keeps a
 * persistent id, also while it is hidden for a short while.
 *
 * Boxes are normalised (0..1), x/y = top-left.  The Kalman state is (cx, cy, aspect, height) with a velocity for each,
 * exactly like the original ByteTrack/DeepSORT; because every noise matrix there is diagonal the filter splits into
 * four independent 2-state filters, which is what is implemented here.
 */
final class ByteTrack {
    static final int NEW = 0, TRACKED = 1, LOST = 2;

    static final class Trk {
        int id, state = NEW, hits = 0;
        String label;
        float score;
        long lastUpdateMs, createdMs;
        final Kf[] kf = new Kf[4];                 // cx, cy, a, h
        float x, y, w, h;                          // current box (updated on every step)

        void boxFromState() {
            float cx = kf[0].p, cy = kf[1].p, a = Math.max(0.05f, kf[2].p), hh = Math.max(0.005f, kf[3].p);
            w = a * hh; h = hh; x = cx - w / 2; y = cy - h / 2;
        }
        Trk copy() {
            Trk t = new Trk(); t.id = id; t.state = state; t.hits = hits; t.label = label; t.score = score;
            t.lastUpdateMs = lastUpdateMs; t.x = x; t.y = y; t.w = w; t.h = h; return t;
        }
    }

    /** position + velocity Kalman filter for one coordinate. */
    static final class Kf {
        float p, v;
        float p00, p01, p11;
        Kf(float z, float sp, float sv) { p = z; v = 0; p00 = sp * sp; p01 = 0; p11 = sv * sv; }
        void predict(float dt, float qp, float qv) {
            p += v * dt;
            float n00 = p00 + dt * (p01 + p01) + dt * dt * p11 + qp * qp;
            float n01 = p01 + dt * p11;
            float n11 = p11 + qv * qv;
            p00 = n00; p01 = n01; p11 = n11;
        }
        void update(float z, float r) {
            float s = p00 + r * r;
            float k0 = p00 / s, k1 = p01 / s;
            float y = z - p;
            p += k0 * y; v += k1 * y;
            float n00 = (1 - k0) * p00, n01 = (1 - k0) * p01, n11 = p11 - k1 * p01;
            p00 = n00; p01 = n01; p11 = n11;
        }
    }

    static final float HIGH = 0.45f, LOW = 0.12f, NEW_MIN = 0.55f;
    private static final float W_POS = 1f / 20f, W_VEL = 1f / 160f;
    static final long BUFFER_MS = 3000;            // how long a hidden object keeps its id

    private final List<Trk> tracks = new ArrayList<>();
    private int nextId = 1;
    private long lastMs = 0;

    void reset() { tracks.clear(); nextId = 1; lastMs = 0; }

    private Trk make(Detector.Det d, long now) {
        Trk t = new Trk();
        t.id = nextId++; t.label = d.label; t.score = d.score; t.createdMs = now; t.lastUpdateMs = now;
        float cx = d.x + d.w / 2, cy = d.y + d.h / 2, a = d.w / Math.max(1e-4f, d.h), hh = d.h;
        t.kf[0] = new Kf(cx, 2 * W_POS * hh, 10 * W_VEL * hh);
        t.kf[1] = new Kf(cy, 2 * W_POS * hh, 10 * W_VEL * hh);
        t.kf[2] = new Kf(a, 1e-2f, 1e-5f);
        t.kf[3] = new Kf(hh, 2 * W_POS * hh, 10 * W_VEL * hh);
        t.boxFromState();
        t.hits = 1;
        return t;
    }

    private void predict(Trk t, float dt) {
        float hh = Math.max(0.01f, t.kf[3].p);
        t.kf[0].predict(dt, W_POS * hh, W_VEL * hh);
        t.kf[1].predict(dt, W_POS * hh, W_VEL * hh);
        t.kf[2].predict(dt, 1e-2f, 1e-5f);
        t.kf[3].predict(dt, W_POS * hh, W_VEL * hh);
        t.boxFromState();
    }

    private void correct(Trk t, Detector.Det d, long now) {
        float hh = Math.max(0.01f, d.h);
        float cx = d.x + d.w / 2, cy = d.y + d.h / 2, a = d.w / Math.max(1e-4f, d.h);
        t.kf[0].update(cx, W_POS * hh);
        t.kf[1].update(cy, W_POS * hh);
        t.kf[2].update(a, 1e-1f);
        t.kf[3].update(d.h, W_POS * hh);
        t.boxFromState();
        t.score = d.score; t.label = d.label; t.hits++; t.state = TRACKED; t.lastUpdateMs = now;
    }

    /** One detection round. dets may contain low-score detections (LOW..). */
    synchronized void update(List<Detector.Det> dets, long now) {
        float dt = lastMs == 0 ? 1f : Math.max(0.2f, Math.min(4f, (now - lastMs) / 100f));   // 1 unit = 100 ms
        lastMs = now;
        for (Trk t : tracks) predict(t, dt);

        List<Detector.Det> hi = new ArrayList<>(), lo = new ArrayList<>();
        for (Detector.Det d : dets) { if (d.score >= HIGH) hi.add(d); else if (d.score >= LOW) lo.add(d); }

        // ---- stage 1: high-score detections against every track (tracked + lost)
        List<Trk> pool = new ArrayList<>(tracks);
        boolean[] hiUsed = new boolean[hi.size()];
        boolean[] trUsed = new boolean[pool.size()];
        match(pool, hi, trUsed, hiUsed, 0.80f, now);

        // ---- stage 2: low-score detections against the still unmatched tracks that were tracked recently
        List<Trk> rest = new ArrayList<>();
        for (int i = 0; i < pool.size(); i++) if (!trUsed[i] && pool.get(i).state == TRACKED) rest.add(pool.get(i));
        boolean[] rUsed = new boolean[rest.size()];
        boolean[] loUsed = new boolean[lo.size()];
        match(rest, lo, rUsed, loUsed, 0.50f, now);
        for (int i = 0; i < rest.size(); i++) if (!rUsed[i]) rest.get(i).state = LOST;
        for (int i = 0; i < pool.size(); i++) if (!trUsed[i] && pool.get(i).state == NEW) pool.get(i).state = LOST;

        // ---- new tracks from unmatched high-score detections
        for (int i = 0; i < hi.size(); i++) {
            if (!hiUsed[i] && hi.get(i).score >= NEW_MIN) {
                Trk t = make(hi.get(i), now);
                t.state = TRACKED;
                tracks.add(t);
            }
        }
        // ---- drop old lost tracks
        for (int i = tracks.size() - 1; i >= 0; i--) {
            Trk t = tracks.get(i);
            if (t.state == LOST && now - t.lastUpdateMs > BUFFER_MS) tracks.remove(i);
            else if (t.x > 1.3f || t.y > 1.3f || t.x + t.w < -0.3f || t.y + t.h < -0.3f) tracks.remove(i);
        }
    }

    /** Greedy-optimal (Hungarian) assignment of detections to tracks by 1-IoU (same label only). */
    private void match(List<Trk> trs, List<Detector.Det> ds, boolean[] trUsed, boolean[] dUsed, float maxCost, long now) {
        int n = trs.size(), m = ds.size();
        if (n == 0 || m == 0) return;
        float[][] cost = new float[n][m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++) {
                Trk t = trs.get(i); Detector.Det d = ds.get(j);
                cost[i][j] = t.label.equals(d.label) ? 1f - iou(t.x, t.y, t.w, t.h, d.x, d.y, d.w, d.h) : 1f;
            }
        int[] asg = hungarian(cost, n, m);
        for (int i = 0; i < n; i++) {
            int j = asg[i];
            if (j < 0 || cost[i][j] > maxCost) continue;
            correct(trs.get(i), ds.get(j), now);
            trUsed[i] = true; dUsed[j] = true;
        }
    }

    /** Minimum-cost assignment (rows -> columns) for a rectangular matrix. Returns column per row or -1. */
    static int[] hungarian(float[][] a, int n, int m) {
        boolean tr = n > m;                        // algorithm needs rows <= columns
        int R = tr ? m : n, C = tr ? n : m;
        double[][] c = new double[R + 1][C + 1];
        for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) c[i + 1][j + 1] = tr ? a[j][i] : a[i][j];
        double[] u = new double[R + 1], v = new double[C + 1];
        int[] p = new int[C + 1], way = new int[C + 1];
        for (int i = 1; i <= R; i++) {
            p[0] = i;
            int j0 = 0;
            double[] minv = new double[C + 1];
            boolean[] used = new boolean[C + 1];
            java.util.Arrays.fill(minv, Double.MAX_VALUE);
            do {
                used[j0] = true;
                int i0 = p[j0], j1 = 0;
                double delta = Double.MAX_VALUE;
                for (int j = 1; j <= C; j++) {
                    if (used[j]) continue;
                    double cur = c[i0][j] - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
                for (int j = 0; j <= C; j++) {
                    if (used[j]) { u[p[j]] += delta; v[j] -= delta; } else minv[j] -= delta;
                }
                j0 = j1;
            } while (p[j0] != 0);
            do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0 != 0);
        }
        int[] res = new int[n];
        java.util.Arrays.fill(res, -1);
        for (int j = 1; j <= C; j++) {
            if (p[j] == 0) continue;
            if (tr) res[j - 1] = p[j] - 1; else res[p[j] - 1] = j - 1;
        }
        return res;
    }

    /** Snapshot of the tracks that should be shown / used (tracked now, or hidden for under 0.6 s). */
    synchronized List<Trk> active(long now) {
        List<Trk> out = new ArrayList<>();
        for (Trk t : tracks)
            if (t.state == TRACKED || (t.state == LOST && now - t.lastUpdateMs < 600)) { if (t.hits >= 2 || t.state == TRACKED) out.add(t.copy()); }
        return out;
    }

    /** Copy of the track with this id (any state) or null. */
    synchronized Trk byId(int id) {
        for (Trk t : tracks) if (t.id == id) return t.copy();
        return null;
    }

    /** Id of the tracked object that best overlaps the given box (min IoU), or -1. */
    synchronized int bestId(float x, float y, float w, float h, float minIou) {
        int id = -1; float best = minIou;
        for (Trk t : tracks) {
            if (t.state != TRACKED) continue;
            float i = iou(t.x, t.y, t.w, t.h, x, y, w, h);
            if (i > best) { best = i; id = t.id; }
        }
        return id;
    }

    static float iou(float ax, float ay, float aw, float ah, float bx, float by, float bw, float bh) {
        float x1 = Math.max(ax, bx), y1 = Math.max(ay, by), x2 = Math.min(ax + aw, bx + bw), y2 = Math.min(ay + ah, by + bh);
        float inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        float uni = aw * ah + bw * bh - inter;
        return uni <= 0 ? 0 : inter / uni;
    }
}
