// CPU z-buffer for the simulated clutter benchmark. Inputs are local meshes,
// a precomputed 3x4 camera transform with intrinsic projection, and face RGB.
// The owner buffer is isolated from the mapper and used only for scoring.
#include <math.h>
#include <stdint.h>

void draw_clutter(int width, int height, int count, int index,
                  const float *triangles, const uint8_t *colors,
                  const double *matrix, float *depth, uint8_t *rgb, int32_t *owners) {
    for (int face = 0; face < count; face++) {
        double x[3], y[3], inv[3];
        int skip = 0;
        for (int j = 0; j < 3; j++) {
            const float *v = triangles + 9 * face + 3 * j;
            double p[3];
            for (int k = 0; k < 3; k++) {
                const double *r = matrix + 4 * k;
                p[k] = r[0]*v[0] + r[1]*v[1] + r[2]*v[2] + r[3];
            }
            if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) || p[2] < .01) {
                skip = 1;
                break;
            }
            inv[j] = 1 / p[2];
            x[j] = p[0] * inv[j];
            y[j] = p[1] * inv[j];
        }
        if (skip) continue;
        double left = fmin(x[0], fmin(x[1], x[2])), right = fmax(x[0], fmax(x[1], x[2]));
        double top = fmin(y[0], fmin(y[1], y[2])), bottom = fmax(y[0], fmax(y[1], y[2]));
        if (left > width-1 || right < 0 || top > height-1 || bottom < 0) continue;
        int x0 = (int)ceil(fmax(0,left)), x1 = (int)floor(fmin(width-1,right));
        int y0 = (int)ceil(fmax(0,top)), y1 = (int)floor(fmin(height-1,bottom));
        if (x0 > x1 || y0 > y1) continue;
        double ax = x[0]-x[2], ay = y[0]-y[2], bx = x[1]-x[2], by = y[1]-y[2];
        double det = ax*by - ay*bx;
        if (fabs(det)<1e-10) continue;
        for (int row = y0; row <= y1; row++) {
            for (int col = x0; col <= x1; col++) {
                double u = col-x[2], v = row-y[2];
                double a = (u*by-v*bx)/det, b = (v*ax-u*ay)/det, c = 1-a-b;
                if (a < -1e-8 || b < -1e-8 || c < -1e-8) continue;
                float z = (float)(1/(a*inv[0]+b*inv[1]+c*inv[2]));
                int pixel = row*width+col;
                if (z >= depth[pixel]) continue;
                depth[pixel] = z;
                owners[pixel] = index;
                for (int channel = 0; channel < 3; channel++)
                    rgb[pixel*3+channel] = colors[face*3+channel];
            }
        }
    }
}
