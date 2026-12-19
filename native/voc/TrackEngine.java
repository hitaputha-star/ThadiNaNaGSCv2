package local.djiunchained.voc;

import android.content.Context;
import android.graphics.Bitmap;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Object tracking + AI detection for the N3 video. Works on the NV21 frame the plugin already
 * builds (so no extra decoding). Boxes are painted straight into that frame before JPEG encoding.
 */
final class TrackEngine {
    private static final int TRACK_W = 256;

    final Tracker tracker = new Tracker();
    private interface Backend {
        boolean ready();
        java.util.List<Detector.Det> detect(Bitmap b);
        void close();
    }
    private volatile Backend backend;
    private volatile boolean closed = false;
    // ---- ByteTrack: persistent ids for every detected object; lockId = the id NanoTrack is following
    final ByteTrack bt = new ByteTrack();
    private volatile List<ByteTrack.Trk> btOut = new ArrayList<>();
    private volatile int lockId = -1;
    volatile String model = "none";
    private ExecutorService detExec;
    private final AtomicBoolean detBusy = new AtomicBoolean(false);
    private volatile List<Detector.Det> dets = new ArrayList<>();
    private volatile long detSeq = 0, detTimeMs = 0;
    private long detHandled = 0, lastDetMs = 0;
    volatile boolean detOn = true;
    volatile int detRate = 5;
    private volatile String trackLabel = null;
    private volatile float[] pendingInit = null;
    private volatile float[] pendingTap = null;
    private volatile boolean manualBox = false;
    private byte[] gray;
    private byte[] curNv; private int curOw, curOh;
    volatile String error = "";

    private Context appCtx;
    volatile int modelPref = 0;                     // 0 = YOLO11n (TFLite), 1 = EfficientDet, 2 = YOLO11n NCNN/Vulkan (chosen by the user, never switched automatically)
    private long lostSince = 0;

    // ---- NanoTrack (optional; falls back to the built-in tracker) ----
    // ---- facing direction (MediaPipe Pose on a crop of the tracked person; display only) ----
    volatile boolean poseOn = false;
    private PoseEstimator pose;
    private boolean poseTried = false;
    private final java.util.concurrent.atomic.AtomicBoolean poseBusy = new java.util.concurrent.atomic.AtomicBoolean(false);
    private ExecutorService poseExec;
    private long lastPoseMs = 0;
    volatile String faceLabel = "";
    volatile int faceAng = -1;
    volatile String poseError = "";
    private final String[] faceHist = new String[5];
    private int faceHistN = 0;
    private long faceMs = 0;

    void setPose(boolean on) { poseOn = on; if (!on) { faceLabel = ""; faceAng = -1; faceHistN = 0; } }

    private void maybePose(byte[] nv, int ow, int oh, long now) {
        if (!poseOn || tracker.state != Tracker.TRACKING) { if (now - faceMs > 1500) faceLabel = ""; return; }
        if (trackLabel != null && !"person".equals(trackLabel)) return;
        if (poseBusy.get() || now - lastPoseMs < 200) return;
        if (!poseTried && appCtx != null) {
            poseTried = true;
            final ExecutorService pinit = Executors.newSingleThreadExecutor();
            poseExec = pinit;
            pinit.execute(() -> { PoseEstimator pn = new PoseEstimator(appCtx); if (closed) { pn.close(); return; } pose = pn; if (!pn.ready) poseError = pn.error; });
            return;
        }
        PoseEstimator pe = pose;
        if (pe == null || !pe.ready || poseExec == null) return;
        lastPoseMs = now;
        float pad = 0.18f;
        float x0 = Math.max(0f, tracker.nx - tracker.nw * pad), y0 = Math.max(0f, tracker.ny - tracker.nh * pad);
        float x1 = Math.min(1f, tracker.nx + tracker.nw * (1 + pad)), y1 = Math.min(1f, tracker.ny + tracker.nh * (1 + pad));
        int cx = (int) (x0 * ow), cy = (int) (y0 * oh), cw = (int) ((x1 - x0) * ow), ch = (int) ((y1 - y0) * oh);
        if (cw < 32 || ch < 32) return;
        float sc = Math.min(1f, 384f / Math.max(cw, ch));
        int w = Math.max(2, (int) (cw * sc)), h = Math.max(2, (int) (ch * sc));
        int[] px = new int[w * h];
        int base = ow * oh;
        for (int y = 0; y < h; y++) {
            int sy = Math.min(oh - 1, cy + y * ch / h);
            for (int x = 0; x < w; x++) {
                int sx = Math.min(ow - 1, cx + x * cw / w);
                int Y = nv[sy * ow + sx] & 0xFF;
                int ci = base + (sy >> 1) * ow + (sx & ~1);
                int V = (nv[ci] & 0xFF) - 128, U = (nv[ci + 1] & 0xFF) - 128;
                int r = clamp(Y + (int) (1.402f * V)), g = clamp(Y - (int) (0.344f * U + 0.714f * V)), b = clamp(Y + (int) (1.772f * U));
                px[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        final Bitmap bmp = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888);
        final ExecutorService pex = poseExec;
        if (closed || pex == null) return;
        poseBusy.set(true);
        try { pex.execute(() -> {
            try {
                FacingEstimator.Result r = pe.estimate(bmp);
                if (!pe.error.isEmpty()) poseError = pe.error;
                String lab = (r != null && r.ok) ? r.label : "?";
                faceHist[faceHistN++ % faceHist.length] = lab;
                // majority of the last readings (smooths flicker)
                String best = lab; int bc = 0;
                for (String a : faceHist) { if (a == null) continue; int c = 0; for (String b2 : faceHist) if (a.equals(b2)) c++; if (c > bc) { bc = c; best = a; } }
                faceLabel = best;
                faceAng = (r != null && r.ok) ? Math.round(r.angle) : -1;
                faceMs = System.currentTimeMillis();
            } finally {
                poseBusy.set(false);
            }
        }); } catch (java.util.concurrent.RejectedExecutionException e) { poseBusy.set(false); }
    }

    private NanoTracker nano;
    private boolean nanoTried = false;
    volatile int trackerPref = 0;                    // 0 = NanoTrack (if available), 1 = built-in ZNCC
    private boolean nanoActive = false;              // nano was initialised on the current target
    private int nanoLow = 0;
    volatile String trackerName = "zncc";
    volatile String nanoError = "";

    private boolean wantNano() {
        if (trackerPref != 0) return false;
        if (!nanoTried && appCtx != null) {
            nanoTried = true;
            nano = new NanoTracker(appCtx);
            if (!nano.ready) nanoError = nano.error;
        }
        return nano != null && nano.ready;
    }
    private void initNano(byte[] nv, int ow, int oh, float x, float y, float w, float h) {
        nanoActive = false; nanoLow = 0;
        if (wantNano() && nano.init(nv, ow, oh, x, y, w, h)) { nanoActive = true; trackerName = "nano"; }
        else { trackerName = "zncc"; if (nano != null && !nano.ready) nanoError = nano.error; }
    }

    void start(Context ctx, int pref) {
        if (detExec != null) return;
        closed = false;
        appCtx = ctx.getApplicationContext();
        modelPref = pref;
        detExec = Executors.newSingleThreadExecutor();
        detExec.execute(this::loadBackend);
    }

    /** Switch the detection model (runs on the detector thread, after any detection in progress). */
    void setModel(int pref) {
        if (pref == modelPref || detExec == null) return;
        modelPref = pref;
        final Backend old = backend;
        backend = null;
        model = "loading";
        detExec.execute(() -> {
            try { if (old != null) old.close(); } catch (Throwable ignored) { }
            loadBackend();
        });
    }

    private void loadBackend() {
        error = "";
        Context app = appCtx;
        if (modelPref == 2) {                                    // YOLO11n 416 on NCNN (Vulkan GPU if possible)
            final NcnnYolo n = new NcnnYolo(app);
            if (n.ready && !closed) {
                backend = new Backend() {
                    public boolean ready() { return n.ready; }
                    public java.util.List<Detector.Det> detect(Bitmap b) { return n.detect(b); }
                    public void close() { n.close(); }
                };
                model = "yolo11n-ncnn-" + n.info;
                return;
            }
            error = n.error;
            model = "none";                          // chosen but not usable: do NOT silently switch
            return;
        }
        if (modelPref == 0) {
            if (YoloDetector.present(app)) {
                final YoloDetector y = new YoloDetector(app);
                if (y.ready) {
                    backend = new Backend() {
                        public boolean ready() { return y.ready; }
                        public java.util.List<Detector.Det> detect(Bitmap b) { return y.detect(b); }
                        public void close() { y.close(); }
                    };
                    model = "yolo11n";
                    return;
                }
                error = y.error;
            } else {
                error = "yolo11n.tflite not in app";
            }
            model = "none";                          // YOLO was chosen but is not usable: do NOT silently switch
            return;
        }
        final Detector m = new Detector(app);
        if (!m.ready) { error = m.error; model = "none"; return; }
        backend = new Backend() {
            public boolean ready() { return m.ready; }
            public java.util.List<Detector.Det> detect(Bitmap b) { return m.detect(b); }
            public void close() { m.close(); }
        };
        model = "efficientdet";
    }

    /**
     * Stops everything. The native models (YOLO/TFLite, NCNN, MediaPipe pose) must never be closed while a worker
     * thread is still inside them (that was the STOP -> START crash), so the threads are waited for first.
     * If a thread does not finish in time the models are left open (a small leak) instead of crashing the app.
     */
    void close() {
        closed = true;
        tracker.stop();
        ExecutorService de = detExec, pe = poseExec;
        detExec = null; poseExec = null;
        if (de != null) de.shutdownNow();
        if (pe != null) pe.shutdownNow();
        boolean detDone = true, poseDone = true;
        try { if (de != null) detDone = de.awaitTermination(4, java.util.concurrent.TimeUnit.SECONDS); } catch (InterruptedException e) { detDone = false; Thread.currentThread().interrupt(); }
        try { if (pe != null) poseDone = pe.awaitTermination(4, java.util.concurrent.TimeUnit.SECONDS); } catch (InterruptedException e) { poseDone = false; Thread.currentThread().interrupt(); }
        Backend b = backend;
        backend = null;
        if (detDone) { try { if (b != null) b.close(); } catch (Throwable ignored) { } }
        PoseEstimator p = pose;
        pose = null; poseTried = false;
        if (poseDone) { try { if (p != null) p.close(); } catch (Throwable ignored) { } }
        detBusy.set(false); poseBusy.set(false);
        pendingInit = null; pendingTap = null; trackLabel = null; lockId = -1;
        synchronized (bt) { bt.reset(); }
        btOut = new ArrayList<>();
        dets = new ArrayList<>();
        model = "none";
    }

    // ------------------------------------------------------------ commands (from the HTTP server)
    void startBox(float x, float y, float w, float h) {
        manualBox = true; trackLabel = null;
        pendingInit = new float[]{x, y, w, h};
    }

    void tap(float x, float y) {
        pendingTap = new float[]{x, y};
    }

    void setTracker(int pref) { trackerPref = pref == 1 ? 1 : 0; if (trackerPref == 1) { nanoActive = false; trackerName = "zncc"; } }

    void stopTrack() {
        nanoActive = false; lockId = -1;
        pendingInit = null; pendingTap = null; trackLabel = null; tracker.stop();
    }

    void setDet(Boolean on, Integer rate) {
        if (on != null) detOn = on;
        if (rate != null) detRate = Math.max(1, Math.min(30, rate));
    }

    // ------------------------------------------------------------ per frame
    /** nv21 is ow x oh (NV21). Runs tracker, feeds the detector, then paints boxes into nv21. */
    void process(byte[] nv21, int ow, int oh, long nowMs) {
        curNv = nv21; curOw = ow; curOh = oh;
        boolean tracking = tracker.state != Tracker.OFF || pendingInit != null || pendingTap != null;
        if (detOn || tracking) maybeDetect(nv21, ow, oh, nowMs);
        if (tracking) runTracker(nv21, ow, oh);
        maybePose(nv21, ow, oh, nowMs);
        drawOverlay(nv21, ow, oh);
    }

    private void runTracker(byte[] nv, int ow, int oh) {
        int gw = TRACK_W, gh = Math.max(8, Math.round(TRACK_W * (float) oh / ow));
        if (gray == null || gray.length != gw * gh) gray = new byte[gw * gh];
        float fx = ow / (float) gw, fy = oh / (float) gh;
        for (int y = 0; y < gh; y++) {
            int sy = Math.min(oh - 2, (int) (y * fy)) * ow;
            for (int x = 0; x < gw; x++) {
                int sx = Math.min(ow - 2, (int) (x * fx));
                int a = nv[sy + sx] & 0xFF, b = nv[sy + sx + 1] & 0xFF,
                    c = nv[sy + ow + sx] & 0xFF, d = nv[sy + ow + sx + 1] & 0xFF;
                gray[y * gw + x] = (byte) ((a + b + c + d) >> 2);
            }
        }
        float[] tp = pendingTap;
        if (tp != null) { pendingTap = null; handleTap(tp[0], tp[1]); }
        float[] p = pendingInit;
        if (p != null) {
            pendingInit = null;
            tracker.init(gray, gw, gh, p[0], p[1], p[2], p[3]);
            lockId = bt.bestId(p[0], p[1], p[2], p[3], 0.40f);
            initNano(nv, ow, oh, p[0], p[1], p[2], p[3]);
            if (trackLabel == null || manualBox) {
                manualBox = false; trackLabel = null; float bi = 0.5f;
                for (Detector.Det d : dets) {
                    float i = iou(p[0], p[1], p[2], p[3], d.x, d.y, d.w, d.h);
                    if (i > bi) { bi = i; trackLabel = d.label; }
                }
            }
        } else {
            if (nanoActive && nano != null && nano.ready) {
                float[] r = nano.update(nv, ow, oh);
                if (r != null && nano.score >= 0.30f) {
                    nanoLow = 0;
                    tracker.force(Tracker.TRACKING, nano.score, r[0], r[1], r[2], r[3]);
                } else {
                    if (r != null) tracker.force(tracker.state, nano.score, r[0], r[1], r[2], r[3]);
                    if (++nanoLow > 12) tracker.force(Tracker.LOST, nano.score, tracker.nx, tracker.ny, tracker.nw, tracker.nh);
                }
                if (!nano.ready) { nanoActive = false; trackerName = "zncc"; nanoError = nano.error; }
            } else {
                tracker.update(gray, gw, gh);
            }
            reconcile(gray, gw, gh);
        }
    }

    private void maybeDetect(byte[] nv, int ow, int oh, long now) {
        Backend d = backend;
        ExecutorService ex = detExec;
        if (closed || !detOn || d == null || !d.ready() || detBusy.get() || ex == null) return;
        if (now - lastDetMs < 1000L / Math.max(1, detRate)) return;
        lastDetMs = now;
        int w = Math.min(ow, 640), h = Math.max(2, Math.round(oh * (w / (float) ow)));
        int[] px = new int[w * h];
        int base = ow * oh;
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sx = Math.min(ow - 1, x * ow / w), sy = Math.min(oh - 1, y * oh / h);
                int Y = nv[sy * ow + sx] & 0xFF;
                int ci = base + (sy >> 1) * ow + (sx & ~1);
                int V = (nv[ci] & 0xFF) - 128, U = (nv[ci + 1] & 0xFF) - 128;
                int r = clamp(Y + (int) (1.402f * V)), g = clamp(Y - (int) (0.344f * U + 0.714f * V)), b = clamp(Y + (int) (1.772f * U));
                px[y * w + x] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
        final Bitmap in = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888);
        detBusy.set(true);
        try { ex.execute(() -> {
            try {
                List<Detector.Det> all = d.detect(in);
                List<Detector.Det> shown = new ArrayList<>();
                for (Detector.Det x : all) if (x.score >= 0.35f) shown.add(x);
                long tnow = System.currentTimeMillis();
                bt.update(all, tnow);
                btOut = bt.active(tnow);
                dets = shown;
                detTimeMs = tnow;
                detSeq++;
            } finally {
                detBusy.set(false);
            }
        }); } catch (java.util.concurrent.RejectedExecutionException e) { detBusy.set(false); }
    }

    private static int clamp(int v) { return v < 0 ? 0 : Math.min(255, v); }

    private static float iou(float ax, float ay, float aw, float ah, float bx, float by, float bw, float bh) {
        float x1 = Math.max(ax, bx), y1 = Math.max(ay, by), x2 = Math.min(ax + aw, bx + bw), y2 = Math.min(ay + ah, by + bh);
        float inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
        float uni = aw * ah + bw * bh - inter;
        return uni <= 0 ? 0 : inter / uni;
    }

    private void handleTap(float tx, float ty) {
        List<Detector.Det> L = dets;
        Detector.Det best = null; float bestA = 9f;
        for (Detector.Det d : L)
            if (tx >= d.x && tx <= d.x + d.w && ty >= d.y && ty <= d.y + d.h && d.w * d.h < bestA) { best = d; bestA = d.w * d.h; }
        if (best == null) {
            float bd = 0.15f;
            for (Detector.Det d : L) {
                float dd = (float) Math.hypot(d.x + d.w / 2 - tx, d.y + d.h / 2 - ty);
                if (dd < bd) { bd = dd; best = d; }
            }
        }
        if (best == null) { error = "no detected object there (draw a box instead)"; return; }
        trackLabel = best.label;
        pendingInit = new float[]{best.x, best.y, best.w, best.h};
    }

    /** Detection-driven tracking: every new detection of the same class re-anchors the tracker. */
    private void reconcile(byte[] g, int gw, int gh) {
        if (detSeq == detHandled) return;
        detHandled = detSeq;
        long now = System.currentTimeMillis();
        if (now - detTimeMs > 1500) return;
        String lab = trackLabel;
        if (tracker.state == Tracker.OFF) return;
        // 1) follow the persistent ByteTrack id (survives other people walking past, short occlusions)
        if (lockId >= 0) {
            ByteTrack.Trk lt = bt.byId(lockId);
            if (lt != null && lt.state == ByteTrack.TRACKED && now - detTimeMs < 1500) {
                boolean ok;
                if (tracker.state == Tracker.TRACKING) {
                    float ov = iou(tracker.nx, tracker.ny, tracker.nw, tracker.nh, lt.x, lt.y, lt.w, lt.h);
                    if (ov > 0.65f) return;                      // NanoTrack is already on it: leave it alone (smooth)
                    ok = ov > 0.15f;                             // drifted a little: re-anchor on the same id
                } else ok = true;                                // lost: jump back to the same id
                if (ok) {
                    lostSince = 0;
                    tracker.init(g, gw, gh, lt.x, lt.y, lt.w, lt.h);
                    if (curNv != null) initNano(curNv, curOw, curOh, lt.x, lt.y, lt.w, lt.h);
                    return;
                }
            }
            if (lt != null && tracker.state == Tracker.TRACKING) return;     // id still alive but hidden: keep following with NanoTrack
        }
        if (lab == null) return;
        List<Detector.Det> L = dets;
        float tx = tracker.nx + tracker.nw / 2f, ty = tracker.ny + tracker.nh / 2f;
        Detector.Det pick = null;
        if (tracker.state == Tracker.TRACKING) {
            lostSince = 0;
            float bi = 0.2f;
            for (Detector.Det d : L) {
                if (!lab.equals(d.label)) continue;
                float i = iou(tracker.nx, tracker.ny, tracker.nw, tracker.nh, d.x, d.y, d.w, d.h);
                if (i > bi) { bi = i; pick = d; }
            }
        } else {                                                  // LOST: look for the same kind of object again
            if (lostSince == 0) lostSince = now;
            float bi = 0.05f, bd = 0.20f;
            int same = 0; Detector.Det only = null;
            for (Detector.Det d : L) {
                if (!lab.equals(d.label)) continue;
                same++; only = d;
                float i = iou(tracker.nx, tracker.ny, tracker.nw, tracker.nh, d.x, d.y, d.w, d.h);
                if (i > bi) { bi = i; pick = d; }
            }
            if (pick == null) {
                for (Detector.Det d : L) {
                    if (!lab.equals(d.label)) continue;
                    float dd = (float) Math.hypot(d.x + d.w / 2 - tx, d.y + d.h / 2 - ty);
                    if (dd < bd) { bd = dd; pick = d; }
                }
            }
            if (pick == null && same == 1 && now - lostSince < 5000) pick = only;   // the only one of its kind
        }
        if (pick != null) {
            tracker.init(g, gw, gh, pick.x, pick.y, pick.w, pick.h); lostSince = 0;
            if (curNv != null) initNano(curNv, curOw, curOh, pick.x, pick.y, pick.w, pick.h);
        }
    }

    // ------------------------------------------------------------ status
    String json() {
        int st = tracker.state;
        StringBuilder sb = new StringBuilder();
        sb.append("\"track\":{\"state\":").append(pendingInit != null && st == Tracker.OFF ? 3 : st)
          .append(",\"score\":").append(String.format(java.util.Locale.ROOT, "%.2f", tracker.score))
          .append(",\"x\":").append(String.format(java.util.Locale.ROOT, "%.4f", tracker.nx))
          .append(",\"y\":").append(String.format(java.util.Locale.ROOT, "%.4f", tracker.ny))
          .append(",\"w\":").append(String.format(java.util.Locale.ROOT, "%.4f", tracker.nw))
          .append(",\"h\":").append(String.format(java.util.Locale.ROOT, "%.4f", tracker.nh)).append("}");
        sb.append(",\"det\":{\"on\":").append(detOn).append(",\"rate\":").append(detRate)
          .append(",\"ready\":").append(backend != null && backend.ready())
          .append(",\"model\":\"").append(model).append("\"")
          .append(",\"dm\":").append(modelPref)
          .append(",\"tm\":").append(trackerPref)
          .append(",\"tk\":\"").append(trackerName).append("\"")
          .append(",\"pose\":").append(poseOn ? 1 : 0)
          .append(",\"face\":\"").append(faceLabel).append("\"")
          .append(",\"fa\":").append(faceAng)
          .append(",\"n\":").append(dets.size())
          .append(",\"lock\":").append(lockId)
          .append(",\"ids\":").append(btOut.size())
          .append(",\"label\":\"").append(trackLabel == null ? "" : trackLabel).append("\"}");
        return sb.toString();
    }

    // ------------------------------------------------------------ painting boxes into NV21
    private void drawOverlay(byte[] nv, int ow, int oh) {
        long now = System.currentTimeMillis();
        if (detOn && now - detTimeMs < 1500) {
            for (ByteTrack.Trk d : btOut) {
                if (tracker.state != Tracker.OFF && iou(tracker.nx, tracker.ny, tracker.nw, tracker.nh, d.x, d.y, d.w, d.h) > 0.5f) continue;
                int[] c = "person".equals(d.label) ? new int[]{157, 183, 45}
                        : isVehicle(d.label) ? new int[]{210, 51, 160} : new int[]{177, 66, 184};
                rect(nv, ow, oh, d.x, d.y, d.w, d.h, c, 2);
                digits(nv, ow, oh, d.x, d.y, d.id, c);
            }
        }
        int st = tracker.state;
        if (st != Tracker.OFF) {
            int[] tc = st == Tracker.TRACKING ? new int[]{182, 94, 42} : new int[]{118, 95, 226};
            rect(nv, ow, oh, tracker.nx, tracker.ny, tracker.nw, tracker.nh, tc, 3);
            if (lockId >= 0) digits(nv, ow, oh, tracker.nx, tracker.ny, lockId, tc);
        }
    }

    // tiny 3x5 digit font for the ids (no text rendering is available on the raw NV21 frame)
    private static final String[] FONT = {"111101101101111", "010110010010111", "111001111100111", "111001111001111", "101101111001001",
            "111100111001111", "111100111101111", "111001001001001", "111101111101111", "111101111001111"};
    private static void digits(byte[] nv, int ow, int oh, float nx, float ny, int n, int[] yuv) {
        String t = Integer.toString(Math.max(0, n));
        int sc = Math.max(2, oh / 160);                      // pixel size of one font dot
        int cw = 4 * sc, chh = 5 * sc;
        int x0 = Math.max(0, Math.round(nx * ow)), y0 = Math.round(ny * oh) - chh - 4;
        if (y0 < 2) y0 = Math.round(ny * oh) + 4;
        for (int k = 0; k < t.length(); k++) {
            String g = FONT[t.charAt(k) - '0'];
            for (int gy = 0; gy < 5; gy++)
                for (int gx = 0; gx < 3; gx++)
                    if (g.charAt(gy * 3 + gx) == '1')
                        for (int dy = 0; dy < sc; dy++)
                            for (int dx = 0; dx < sc; dx++)
                                px(nv, ow, oh, x0 + k * cw + gx * sc + dx, y0 + gy * sc + dy, yuv);
        }
    }

    private static boolean isVehicle(String l) {
        return l.equals("car") || l.equals("bus") || l.equals("truck") || l.equals("motorcycle")
                || l.equals("bicycle") || l.equals("train") || l.equals("boat") || l.equals("airplane");
    }

    private static void rect(byte[] nv, int ow, int oh, float nx, float ny, float nw, float nh, int[] yuv, int t) {
        int x0 = Math.max(0, Math.round(nx * ow)), y0 = Math.max(0, Math.round(ny * oh));
        int x1 = Math.min(ow - 1, Math.round((nx + nw) * ow)), y1 = Math.min(oh - 1, Math.round((ny + nh) * oh));
        if (x1 - x0 < 4 || y1 - y0 < 4) return;
        for (int k = 0; k < t; k++) {
            for (int x = x0; x <= x1; x++) { px(nv, ow, oh, x, y0 + k, yuv); px(nv, ow, oh, x, y1 - k, yuv); }
            for (int y = y0; y <= y1; y++) { px(nv, ow, oh, x0 + k, y, yuv); px(nv, ow, oh, x1 - k, y, yuv); }
        }
    }

    private static void px(byte[] nv, int ow, int oh, int x, int y, int[] yuv) {
        if (x < 0 || y < 0 || x >= ow || y >= oh) return;
        nv[y * ow + x] = (byte) yuv[0];
        int ci = ow * oh + (y >> 1) * ow + (x & ~1);
        nv[ci] = (byte) yuv[2];
        nv[ci + 1] = (byte) yuv[1];
    }
}
