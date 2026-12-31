/* Count the six RGB-D tests without allocating a shift x ray image.
 * Inputs are projected with the same matrices as the NumPy implementation.
 * Missing and out-of-view rays stay in the denominator. */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>

void survey_votes(size_t n, size_t shifts, size_t h, size_t w,
                  const double *q, const double *offsets,
                  const int32_t *source, int32_t i, const int16_t *colors,
                  const int32_t *labels, int32_t j, const uint8_t *rgb,
                  const float *depth, const float *near_depth, double *out) {
    for (size_t s = 0; s < shifts; ++s) {
        const double *delta = offsets + 3*s;
        size_t count[6] = {0};
        for (size_t k = 0; k < n; ++k) {
            const double *p = q + 3*k;
            double z = p[2] + delta[2];
            if (!(z > 0.01)) continue;
            double x = nearbyint((p[0] + delta[0]) / z);
            double y = nearbyint((p[1] + delta[1]) / z);
            if (!(x >= 0 && x < w && y >= 0 && y < h)) continue;
            size_t pixel = (size_t)y*w + (size_t)x;
            count[3] += near_depth[pixel] > z + 0.004;
            if (source[k] != i || labels[pixel] != j) continue;
            double error = fabs(depth[pixel] - z);
            count[0] += error < 0.001;
            count[1] += error < 0.002;
            count[2] += error < 0.004;
            const uint8_t *dst = rgb + 3*pixel;
            const int16_t *src = colors + 3*k;
            count[4] += error < 0.003 && abs(dst[0]-src[0]) < 25
                        && abs(dst[1]-src[1]) < 25 && abs(dst[2]-src[2]) < 25;
            count[5]++;
        }
        for (size_t t = 0; t < 6; ++t) out[6*s+t] = (double)count[t] / n;
    }
}

/* Rule out 10 mm gaps before sorting each full point cloud.
 * Adjacent occupied bins, or occupied bins separated by one empty bin,
 * imply a gap of at most 3/320 m. Process anything else in NumPy. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <stdlib.h>

static int connected(const float *z, size_t stride, const double *r,
                     const int32_t *box, const uint8_t *mask) {
    uint8_t seen[2][512] = {{0}};
    int start[2], first[2]={512,512}, last[2]={0,0}, empty=1;
    for (int y=box[1]; y<box[3]; ++y) {
        for (int x=box[0]; x<box[2]; ++x) {
            if (!*mask++) continue;
            double d=z[y*stride+x];
            if (!(d>0 && d<=32)) return 0;
            for (int i=0; i<2; ++i) {
                const double *p=r+3*i;
                double pos=(p[0]*x+p[1]*y+p[2])*d;
                if (!(fabs(pos)<10000)) return 0;
                int bin=(int)floor(320.0*pos);
                if (empty) start[i]=bin-256;
                int j=bin-start[i];
                if (j<0 || j>=512) return 0;
                if (j<first[i]) first[i]=j;
                if (j>last[i]) last[i]=j;
                seen[i][j]=1;
            }
            empty=0;
        }
    }
    for (int i=0; i<2; ++i)
        for (int j=first[i]+1; j<last[i]; ++j)
            if (!(seen[i][j] | seen[i][j-1])) return 0;
    return !empty;
}

void survey_connected(size_t h, size_t w, size_t count, size_t bytes,
                      const float *depth, const double *rays,
                      const int32_t *boxes, const uint8_t *masks, uint8_t *ok) {
    for (size_t i=0; i<count; ++i) {
        const int32_t *b=boxes+4*i;
        if (b[0]<0 || b[1]<0 || b[2]<=b[0] || b[3]<=b[1]
            || (size_t)b[2]>w || (size_t)b[3]>h) return;
        size_t n=(size_t)(b[2]-b[0])*(b[3]-b[1]);
        if (n>bytes) return;
        ok[i]=connected(depth,w,rays,b,masks);
        masks+=n;
        bytes-=n;
    }
}

/* Keep the original NumPy projection and anchor comparisons. Accumulate
 * the owner and clearance counts without per-ray gathers or extra images. */
void survey_projected(size_t n, size_t m, size_t h, size_t w, size_t count,
                      const double *q, const int32_t *source, const int16_t *colors,
                      const int32_t *labels, const uint8_t *rgb,
                      const float *depth, const float *near_depth,
                      const double *levels, const double *ray, double origin,
                      int32_t *votes, int32_t *counts) {
    for (size_t k=0; k<count; ++k) {
        int32_t i=source[k];
        if (i<0 || (size_t)i>=n) continue;
        counts[i]++;
        double z=q[3*k+2];
        if (!(z>0.01)) continue;
        double x=nearbyint(q[3*k]/z), y=nearbyint(q[3*k+1]/z);
        if (!(x>=0 && x<w && y>=0 && y<h)) continue;
        size_t addr=(size_t)y*w+(size_t)x;
        counts[n+i]+=near_depth[addr]>z+0.008;
        counts[2*n+i]+=near_depth[addr]>z+0.004;
        int32_t j=labels[addr];
        if (j==-1 && near_depth[addr]>z+0.003 && x>=1 && x<w-1 && y>=1 && y<h-1) {
            double world=depth[addr]*(ray[0]*x+ray[1]*y+ray[2])+origin;
            if (fabs(world-levels[i])<=0.001) counts[3*n+i]++;
        }
        if (j<0 || (size_t)j>=m || !(fabs(depth[addr]-z)<0.003)) continue;
        const uint8_t *dst=rgb+3*addr;
        const int16_t *src=colors+3*k;
        if (abs(dst[0]-src[0])<=18 && abs(dst[1]-src[1])<=18
            && abs(dst[2]-src[2])<=18) votes[(size_t)i*m+j]++;
    }
}

void survey_inside(size_t n, size_t m, size_t count, const double *q,
                   const int32_t *source, const int64_t *winner,
                   const int32_t *boxes, uint8_t *mask, int32_t *hits) {
    for (size_t k=0; k<count; ++k) {
        int32_t i=source[k];
        if (i<0 || (size_t)i>=n) continue;
        int64_t j=winner[i];
        if (j<0 || (size_t)j>=m) continue;
        const int32_t *b=boxes+4*j;
        double z=q[3*k+2];
        if (!(z>0.01)) continue;
        double x=q[3*k]/z,y=q[3*k+1]/z;
        if (x>=b[0]-2.0 && x<b[2]+2.0 && y>=b[1]-2.0 && y<b[3]+2.0) {
            mask[k]=1;
            hits[i]++;
        }
    }
}

/* Only certify connected samples. Suspected gaps and nonfinite clouds
 * remain on the exact sorted interval path. */
void survey_extents(size_t n, size_t count, const int64_t *offsets,
                    const double *world, const int32_t *source,
                    double *lo, double *hi, uint8_t *ok) {
    for (size_t i=0; i<n; ++i) {
        int64_t begin=offsets[i], end=offsets[i+1];
        if (begin<0 || end<begin || (size_t)end>count) return;
        uint8_t seen[2][512]={{0}};
        int start[2], first[2]={512,512}, last[2]={0,0}, size=0, fallback=0;
        for (int64_t k=begin; k<end; ++k) {
            if (source[k]!=(int32_t)i) continue;
            for (int axis=0; axis<2; ++axis) {
                double pos=world[3*k+axis];
                if (!(fabs(pos)<10000)) {fallback=1;break;}
                int bin=(int)floor(320.0*pos);
                if (!size) start[axis]=bin-256;
                int j=bin-start[axis];
                if (j<0 || j>=512) {fallback=1;break;}
                if (j<first[axis]) first[axis]=j;
                if (j>last[axis]) last[axis]=j;
                seen[axis][j]=1;
                if (pos<lo[2*i+axis]) lo[2*i+axis]=pos;
                if (pos>hi[2*i+axis]) hi[2*i+axis]=pos;
            }
            if (fallback) break;
            ++size;
        }
        if (fallback || size<24) continue;
        for (int a=0; a<2; ++a)
            for (int j=first[a]+1; j<last[a]; ++j)
                if (!(seen[a][j] | seen[a][j-1])) fallback=1;
        ok[i]=!fallback;
    }
}

/* Preserve row-major mask order, including multiply-owned labels. The
 * correspondence sampler mirrors floor(linspace(0,n-1,512)), including
 * the endpoint. Surface anchors use their own original stride. */
int survey_pixels(size_t h, size_t w, size_t n, size_t bytes,
                  size_t points, size_t anchors, const int32_t *boxes,
                  const uint8_t *masks, const int32_t *lengths,
                  int32_t *labels, int64_t *xy, int64_t *surface) {
    size_t p=0, a=0;
    for (size_t i=0; i<n; ++i) {
        const int32_t *box=boxes+4*i;
        if (box[0]<0 || box[1]<0 || box[2]<=box[0] || box[3]<=box[1] ||
            (size_t)box[2]>w || (size_t)box[3]>h || lengths[i]<25) return 0;
        size_t size=(size_t)(box[2]-box[0])*(box[3]-box[1]);
        if (size>bytes) return 0;
        bytes-=size;
        size_t total=lengths[i], step=(total+1023)/1024;
        size_t take=total<512 ? total:512;
        double interval=(double)(total-1)/(double)(take-1);
        size_t ordinal=0, next=0, stride=0, kept=0;
        for (int y=box[1]; y<box[3]; ++y) {
            for (int x=box[0]; x<box[2]; ++x) {
                if (!*masks++) continue;
                int32_t *label=labels+(size_t)y*w+x;
                *label=(*label==-1) ? (int32_t)i : -2;
                if (ordinal==stride) {
                    if (a>=anchors) return 0;
                    surface[2*a]=x; surface[2*a+1]=y;
                    a++; stride+=step;
                }
                if (ordinal==next) {
                    if (p>=points) return 0;
                    xy[2*p]=x; xy[2*p+1]=y; p++;
                    ++kept;
                    next=(kept==take-1) ? total-1 : (size_t)(interval*kept);
                }
                ++ordinal;
            }
        }
        if (ordinal!=total || kept!=take) return 0;
    }
    return !bytes && p==points && a==anchors;
}

/* Inputs have already been projected in NumPy. Integer sums accumulate
 * exactly in double precision, before the original correlation checks. */
void survey_moments(size_t h, size_t w, size_t n, size_t k,
                    const double *q, const int32_t *ids,
                    const int64_t *targets, const int16_t *colors,
                    const int32_t *labels, const uint8_t *rgb,
                    const float *depth, double *stats) {
    for (size_t t=0;t<k;++t) {
        int32_t i=ids[t];
        if (i<0 || (size_t)i>=n) continue;
        double z=q[3*t+2];
        if (!(z>0.01)) continue;
        double x=nearbyint(q[3*t]/z), y=nearbyint(q[3*t+1]/z);
        const int64_t *b=targets+4*i;
        if (!(x>=0 && x<w && y>=0 && y<h &&
              x>=b[0] && x<b[2] && y>=b[1] && y<b[3])) continue;
        size_t pixel=(size_t)y*w+(size_t)x;
        if (labels[pixel]<0 || !(fabs(depth[pixel]-z)<0.003)) continue;
        double *out=stats+18*i;
        out[0]++;
        int diff=0;
        for (int channel=0; channel<3; ++channel) {
            int a=colors[3*t+channel], d=rgb[3*pixel+channel];
            double *s=out+3+5*channel;
            s[0]+=a; s[1]+=d; s[2]+=a*a; s[3]+=d*d; s[4]+=a*d;
            int delta=abs(a-d);
            if (delta>diff) diff=delta;
        }
        out[1]+=diff<=18;
        out[2]+=diff>64;
    }
}

/* Rasterize contiguous label runs only. Negative source IDs are shared or
 * absent rays, so they contribute to neither the top nor the colour mean.
 * The maximum is rounded to float32 before the double-precision depth gate. */
int survey_raster(size_t n, size_t m, const double *centers,
                  const double *size, const double *levels, const int32_t *ids,
                  const double *world, const int16_t *rgb, float *out) {
    size_t cursor = 0;
    for (size_t id=0; id<n; ++id) {
        size_t start=cursor;
        while (cursor<m && (ids[cursor]<0 || (size_t)ids[cursor]==id)) ++cursor;
        if (!isfinite(levels[id]) || cursor==start) continue;
        if (!(size[id]>0 && isfinite(size[id]))) return 0;
        float *raster = out + 5*256*id;
        int bins[512], count[256]={0}, sums[256][3]={{0}};
        double heights[512];
        size_t sample[512], used=0;
        for (size_t k=start; k<cursor; ++k) {
            if (ids[k]<0) continue;
            if (used>=512) return 0;
            double x=((world[3*k]-centers[3*id])/size[id]+0.5)*16;
            double y=((world[3*k+1]-centers[3*id+1])/size[id]+0.5)*16;
            double z=(world[3*k+2]-levels[id])/size[id];
            if (!(isfinite(x) && isfinite(y) && fabs(z)<1e30)) return 0;
            int bin=(y<0?0:y>15?15:(int)y)*16 + (x<0?0:x>15?15:(int)x);
            if ((float)z>=raster[5*bin]) raster[5*bin]=(float)z;
            bins[used]=bin; heights[used]=z; sample[used++]=k;
        }
        for (size_t k=0;k<used;++k) {
            int b=bins[k];
            if (raster[5*b]-heights[k]>=0.05) continue;
            ++count[b];
            for(int ch=0;ch<3;++ch) sums[b][ch]+=rgb[3*sample[k]+ch];
        }
        for (int i=0;i<256;++i) {
            if (!count[i]) continue;
            double scale=0.002/count[i];
            for(int ch=0;ch<3;++ch) raster[5*i+1+ch]=(float)(scale*sums[i][ch]);
            raster[5*i+4]=0.22f;
        }
    }
    return cursor==m;
}

/* Preserve row-major float32 addition order inside each cell. */
void survey_pool(size_t n, size_t group, const float *in, float *out) {
    if (group!=2 && group!=8) return;
    size_t side=16/group;
    for(size_t i=0;i<n;++i) {
        for(size_t y=0;y<16;++y) {
            for(size_t x=0;x<16;++x) {
                const float *pixel=in+((16*i+y)*16+x)*5;
                float *cell=out+((side*i+y/group)*side+x/group)*5;
                for(size_t ch=0;ch<5;++ch) cell[ch]+=pixel[ch];
            }
        }
    }
}
