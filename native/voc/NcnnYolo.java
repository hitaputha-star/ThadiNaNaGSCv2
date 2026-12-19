package local.djiunchained.voc;

import android.content.Context;
import android.content.res.AssetManager;
import android.graphics.Bitmap;

import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;

/**
 * YOLO11n running on NCNN (Vulkan GPU when the phone supports it, otherwise NCNN CPU), input 416x416.
 * Needs two files in the app assets (see native/voc/assets/README.txt):  yolo11n416.param  and  yolo11n416.bin
 * The native library (libvoc_ncnn.so) is only built when the NCNN package could be downloaded at build time;
 * when it is missing this class reports "not available" and the app keeps working with the other models.
 */
final class NcnnYolo {
    static final String PARAM = "yolo11n416.param", BIN = "yolo11n416.bin";
    private static boolean libOk = false;
    private static String libErr = "";
    static {
        try { System.loadLibrary("voc_ncnn"); libOk = true; }
        catch (Throwable t) { libErr = "NCNN library not in this build"; }
    }

    private static native long nCreate(AssetManager am, String param, String bin, int size, boolean vulkan);
    private static native float[] nDetect(long h, int[] argb, int w, int hh);
    private static native String nInfo(long h);
    private static native void nDestroy(long h);

    volatile boolean ready = false;
    volatile String error = "";
    volatile String info = "";
    private long h = 0;
    private static final int S = 416;

    static boolean present(Context ctx) {
        try (InputStream a = ctx.getAssets().open(PARAM); InputStream b = ctx.getAssets().open(BIN)) {
            return a.available() > 0 && b.available() > 0;
        } catch (Throwable t) { return false; }
    }

    NcnnYolo(Context ctx) {
        if (!libOk) { error = libErr; return; }
        if (!present(ctx)) { error = PARAM + " / " + BIN + " not in app"; return; }
        try {
            h = nCreate(ctx.getAssets(), PARAM, BIN, S, true);
            if (h == 0) { error = "NCNN could not load the model"; return; }
            info = nInfo(h);
            ready = true;
        } catch (Throwable t) {
            error = "NCNN unavailable: " + t.getMessage();
        }
    }

    List<Detector.Det> detect(Bitmap bmp) {
        if (!ready || h == 0) return new ArrayList<>();
        try {
            int w = bmp.getWidth(), hh = bmp.getHeight();
            int[] px = new int[w * hh];
            bmp.getPixels(px, 0, w, 0, 0, w, hh);
            float[] o = nDetect(h, px, w, hh);
            if (o == null || o.length < 3) return new ArrayList<>();
            int d1 = (int) o[0], d2 = (int) o[1];
            float[] data = java.util.Arrays.copyOfRange(o, 2, 2 + d1 * d2);
            float scale = Math.min(S / (float) w, S / (float) hh);
            int nw = Math.round(w * scale), nh = Math.round(hh * scale);
            int ox = (S - nw) / 2, oy = (S - nh) / 2;                // same integer padding as the native code
            return YoloPost.decode(data, d1, d2, S, scale, ox, oy, w, hh, 0.15f);
        } catch (Throwable t) {
            error = "ncnn detect: " + t.getMessage();
            return new ArrayList<>();
        }
    }

    void close() {
        ready = false;
        try { if (h != 0) nDestroy(h); } catch (Throwable ignored) { }
        h = 0;
    }
}
