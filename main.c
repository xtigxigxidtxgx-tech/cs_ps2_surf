/* ============================================================================
 * CS 1.6 Surf Base - Pure PS2SDK (C99)
 * Objetivo: PlayStation 2 fisica (USB / uLaunchELF -> cs16_surf.elf)
 * Rendimiento: 60 FPS clavados (NTSC 640x448 / PAL 640x512 auto-detectado)
 *
 * Incluye:
 *  - Doble buffer GS (32-bit RGBA) + Z-Buffer 24-bit + paquetes DMA dobles
 *  - Recorte near-plane real (evita triangulos rotos al pasar por rampas)
 *  - Mapa Surf en el cielo: 10 rampas finas curvadas (Bezier) + deck + meta
 *  - Motor real CS 1.6 / Half-Life (100 Hz fijo, PM_FlyMove 4 planos,
 *    PM_StartGravity/FinishGravity, PM_AirAccelerate 100, sin demo/ejemplo)
 *  - Manos tacticas gemelas a referencia: mangas azul pizarra con puno,
 *    guantes oliva-carbon con protector de nudillos de 4 lomos, dedos
 *    articulados (3 falanges c/u + almohadillas) y pulgar
 *  - Karambit plateado facetado (anillo octogonal izquierdo, empuñadura
 *    oscura estriada y hoja curva en garra gris/plata)
 *  - Animaciones suaves: idle/bob, lag/inclinacion surf, ataque (R1/Cuadrado),
 *    giro en el anillo al inspeccionar (Triangulo/L1)
 *  - DualShock 2 no-bloqueante (no se cuelga si falta o se desconecta el mando)
 *  - Listo para reemplazar/agregar modelos .OBJ convertidos a arrays C luego
 * ============================================================================ */

#include <kernel.h>
#include <sifrpc.h>
#include <loadfile.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <tamtypes.h>
#include <graph.h>
#include <draw.h>
#include <packet.h>
#include <dma.h>
#include <gif_tags.h>
#include <gs_psm.h>
#include <libpad.h>

#define PI_F        3.14159265f
#define DEG2RAD(d)  ((d) * (PI_F / 180.0f))

/* --- Configuracion de pantalla y clipping --- */
static int SCREEN_W = 640;
static int SCREEN_H = 448;
static float HALF_W = 320.0f;
static float HALF_H = 224.0f;
static float OFF_X  = 2048.0f - 320.0f;
static float OFF_Y  = 2048.0f - 224.0f;
static float FOCAL  = 460.0f;

#define NEAR_CLIP       0.12f
#define FAR_CLIP        420.0f
#define MAX_BATCH_TRIS  256
#define MAX_WORLD_TRIS  2048
#define PACKET_QWORDS   32768

/* --- Registros hardware GS (especificacion fija de silicio PS2) --- */
#define PS2_REG_PRIM    0x00ULL
#define PS2_REG_RGBAQ   0x01ULL
#define PS2_REG_XYZ2    0x05ULL
#define PS2_REG_AD      0x0EULL
#define PS2_REG_TEST_1  0x47ULL

static inline u64 ps2_giftag(u32 nloop, u32 eop, u32 pre, u32 prim, u32 flg, u32 nreg) {
    return ((u64)(nloop & 0x7FFF))
         | ((u64)(eop & 1) << 15)
         | ((u64)(pre & 1) << 46)
         | ((u64)(prim & 0x7FF) << 47)
         | ((u64)(flg & 3) << 58)
         | ((u64)(nreg & 0xF) << 60);
}

static inline u64 ps2_prim(u32 type, u32 iip, u32 abe) {
    return ((u64)(type & 7))
         | ((u64)(iip & 1) << 3)
         | ((u64)(abe & 1) << 6);
}

static inline u64 ps2_rgbaq(int r, int g, int b, int a) {
    if (r < 0) r = 0;
    if (r > 255) r = 255;
    if (g < 0) g = 0;
    if (g > 255) g = 255;
    if (b < 0) b = 0;
    if (b > 255) b = 255;
    if (a < 0) a = 0;
    if (a > 255) a = 255;
    return ((u64)(u32)r)
         | ((u64)(u32)g << 8)
         | ((u64)(u32)b << 16)
         | ((u64)(u32)a << 24)
         | ((u64)0x3F800000ULL << 32); /* Q = 1.0f */
}

static inline u64 ps2_xyz2(float sx, float sy, u32 iz) {
    int ix = (int)((sx + OFF_X) * 16.0f);
    int iy = (int)((sy + OFF_Y) * 16.0f);
    if (ix < 0) ix = 0;
    if (ix > 65535) ix = 65535;
    if (iy < 0) iy = 0;
    if (iy > 65535) iy = 65535;
    if (iz > 0x00FFFFFFU) iz = 0x00FFFFFFU;
    return ((u64)(u32)ix)
         | ((u64)(u32)iy << 16)
         | ((u64)iz << 32);
}

static inline u64 ps2_test_z(u32 zte, u32 ztst) {
    /* ZTST: 0=NEVER, 1=ALWAYS, 2=GEQUAL, 3=GREATER */
    return ((u64)(zte & 1) << 16) | ((u64)(ztst & 3) << 17);
}

static inline qword_t *emit_test(qword_t *q, u32 zte, u32 ztst) {
    q->dw[0] = ps2_giftag(1, 0, 0, 0, 0 /* PACKED */, 1);
    q->dw[1] = PS2_REG_AD;
    q++;
    q->dw[0] = ps2_test_z(zte, ztst);
    q->dw[1] = PS2_REG_TEST_1;
    q++;
    return q;
}

/* ============================================================================
 * Matematica 3D ligera (sin dependencias externas, facil de portar a VU0 luego)
 * ============================================================================ */
typedef struct { float x, y, z; } Vec3;
typedef struct { unsigned char r, g, b; } ColorRGB;
typedef struct {
    Vec3 v0, v1, v2;
    ColorRGB c;
    unsigned char emissive; /* 0 = iluminado por el sol, 1 = color plano brillante */
} Tri3D;

static inline Vec3 v3(float x, float y, float z) { Vec3 r = {x, y, z}; return r; }
static inline Vec3 v3_add(Vec3 a, Vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline Vec3 v3_sub(Vec3 a, Vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline Vec3 v3_scale(Vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3_dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3_cross(Vec3 a, Vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline Vec3 v3_norm(Vec3 a) {
    float l2 = v3_dot(a, a);
    if (l2 < 1e-8f) return v3(0.0f, 1.0f, 0.0f);
    float inv = 1.0f / sqrtf(l2);
    return v3_scale(a, inv);
}
static inline Vec3 v3_rot_x(Vec3 v, float a) {
    float c = cosf(a), s = sinf(a);
    return v3(v.x, v.y * c - v.z * s, v.y * s + v.z * c);
}
static inline Vec3 v3_rot_y(Vec3 v, float a) {
    float c = cosf(a), s = sinf(a);
    return v3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}
static inline Vec3 v3_rot_z(Vec3 v, float a) {
    float c = cosf(a), s = sinf(a);
    return v3(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}
static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* ============================================================================
 * Buffer por lotes de triangulos para envio rapido por DMA/GIF
 * ============================================================================ */
typedef struct {
    float sx, sy;
    u32   iz;
    int   r, g, b, a;
} ScreenVert;

typedef struct {
    ScreenVert v[3];
} ScreenTri;

static ScreenTri s_batch[MAX_BATCH_TRIS];
static int s_batch_count = 0;

static qword_t *flush_batch(qword_t *q, u32 abe) {
    if (s_batch_count <= 0) return q;
    int nverts = s_batch_count * 3;
    u32 prim_bits = (u32)ps2_prim(3 /* TRIANGLE */, 1 /* GOURAUD */, abe);

    /* REGLIST con 2 registros por vertice: RGBAQ (0x1) y XYZ2 (0x5) */
    q->dw[0] = ps2_giftag((u32)nverts, 0, 1, prim_bits, 1 /* REGLIST */, 2);
    q->dw[1] = (PS2_REG_XYZ2 << 4) | PS2_REG_RGBAQ;
    q++;

    for (int i = 0; i < s_batch_count; i++) {
        for (int k = 0; k < 3; k++) {
            ScreenVert *sv = &s_batch[i].v[k];
            q->dw[0] = ps2_rgbaq(sv->r, sv->g, sv->b, sv->a);
            q->dw[1] = ps2_xyz2(sv->sx, sv->sy, sv->iz);
            q++;
        }
    }
    s_batch_count = 0;
    return q;
}

static qword_t *push_screen_tri(qword_t *q, ScreenVert a, ScreenVert b, ScreenVert c) {
    if (s_batch_count >= MAX_BATCH_TRIS) {
        q = flush_batch(q, 0);
    }
    s_batch[s_batch_count].v[0] = a;
    s_batch[s_batch_count].v[1] = b;
    s_batch[s_batch_count].v[2] = c;
    s_batch_count++;
    return q;
}

static void project_cam_vert(Vec3 p, ColorRGB col, float shade, int alpha,
                             u32 z_min, u32 z_span, float fog_start, float fog_end,
                             ColorRGB fog_col, ScreenVert *out) {
    float invz = 1.0f / p.z;
    out->sx = HALF_W + p.x * FOCAL * invz;
    out->sy = HALF_H - p.y * FOCAL * invz;

    /* Z invertido: mas cerca = Z mayor para ZTST = GEQUAL */
    float zn = clampf((FAR_CLIP - p.z) / (FAR_CLIP - NEAR_CLIP), 0.0f, 1.0f);
    if (z_span == 0x001F0000U) {
        /* Banda cercana reservada para el viewmodel (Karambit) */
        zn = clampf((3.2f - p.z) / 3.08f, 0.0f, 1.0f);
    } else {
        /* Curva no lineal ligera para mejor precision cerca de la camara */
        zn = clampf(0.18f / (p.z + 0.06f) + zn * 0.25f, 0.0f, 1.0f);
    }
    out->iz = z_min + (u32)(zn * (float)z_span);

    float r = (float)col.r * shade;
    float g = (float)col.g * shade;
    float b = (float)col.b * shade;

    if (fog_end > fog_start) {
        float ft = clampf((p.z - fog_start) / (fog_end - fog_start), 0.0f, 0.78f);
        r = r + ((float)fog_col.r - r) * ft;
        g = g + ((float)fog_col.g - g) * ft;
        b = b + ((float)fog_col.b - b) * ft;
    }

    out->r = (int)r;
    out->g = (int)g;
    out->b = (int)b;
    out->a = alpha;
}

static qword_t *emit_cam_tri(qword_t *q, Vec3 c0, Vec3 c1, Vec3 c2, ColorRGB col,
                             float shade, int is_viewmodel, int double_sided) {
    /* Recorte rapido por plano cercano (z_cam >= NEAR_CLIP) */
    Vec3 in_v[3] = { c0, c1, c2 };
    Vec3 out_v[4];
    int out_n = 0;

    for (int i = 0; i < 3; i++) {
        Vec3 cur = in_v[i];
        Vec3 nxt = in_v[(i + 1) % 3];
        int cur_in = (cur.z >= NEAR_CLIP);
        int nxt_in = (nxt.z >= NEAR_CLIP);

        if (cur_in && nxt_in) {
            out_v[out_n++] = nxt;
        } else if (cur_in && !nxt_in) {
            float t = (NEAR_CLIP - cur.z) / (nxt.z - cur.z);
            out_v[out_n++] = v3(cur.x + (nxt.x - cur.x) * t,
                                cur.y + (nxt.y - cur.y) * t,
                                NEAR_CLIP);
        } else if (!cur_in && nxt_in) {
            float t = (NEAR_CLIP - cur.z) / (nxt.z - cur.z);
            out_v[out_n++] = v3(cur.x + (nxt.x - cur.x) * t,
                                cur.y + (nxt.y - cur.y) * t,
                                NEAR_CLIP);
            out_v[out_n++] = nxt;
        }
    }

    if (out_n < 3) return q;

    u32 z_min  = is_viewmodel ? 0x00E00000U : 0x00000010U;
    u32 z_span = is_viewmodel ? 0x001F0000U : 0x00DF0000U;
    ColorRGB fog = {168, 208, 238};
    float f0 = is_viewmodel ? 999.0f : 75.0f;
    float f1 = is_viewmodel ? 1000.0f : 310.0f;

    ScreenVert sv[4];
    for (int i = 0; i < out_n; i++) {
        /* Variacion Gouraud sutil en altura/profundidad para volumen tipo CS */
        float grad = 0.94f + 0.08f * clampf(out_v[i].y * 0.1f + 0.5f, 0.0f, 1.0f);
        project_cam_vert(out_v[i], col, shade * grad, 0x80, z_min, z_span, f0, f1, fog, &sv[i]);
    }

    int tris = out_n - 2;
    for (int t = 0; t < tris; t++) {
        ScreenVert a = sv[0], b = sv[t + 1], c = sv[t + 2];
        /* Descarte rapido fuera de pantalla */
        if ((a.sx < -80 && b.sx < -80 && c.sx < -80) ||
            (a.sx > SCREEN_W + 80 && b.sx > SCREEN_W + 80 && c.sx > SCREEN_W + 80) ||
            (a.sy < -80 && b.sy < -80 && c.sy < -80) ||
            (a.sy > SCREEN_H + 80 && b.sy > SCREEN_H + 80 && c.sy > SCREEN_H + 80)) {
            continue;
        }
        if (!double_sided) {
            float area = (b.sx - a.sx) * (c.sy - a.sy) - (b.sy - a.sy) * (c.sx - a.sx);
            if (area >= 0.0f) continue;
        }
        q = push_screen_tri(q, a, b, c);
    }
    return q;
}

static qword_t *emit_rect_2d(qword_t *q, float x, float y, float w, float h,
                             ColorRGB top_c, ColorRGB bot_c, int alpha, u32 iz) {
    ScreenVert a = {x,     y,     iz, top_c.r, top_c.g, top_c.b, alpha};
    ScreenVert b = {x + w, y,     iz, top_c.r, top_c.g, top_c.b, alpha};
    ScreenVert c = {x + w, y + h, iz, bot_c.r, bot_c.g, bot_c.b, alpha};
    ScreenVert d = {x,     y + h, iz, bot_c.r, bot_c.g, bot_c.b, alpha};
    q = push_screen_tri(q, a, b, c);
    q = push_screen_tri(q, a, c, d);
    return q;
}

/* ============================================================================
 * Mapa Surf en el Cielo: 10 rampas FINAS y CURVADAS (Bezier cuadratico)
 * Pendiente lateral ~58 grados (normal.y < 0.70) ideal para surf CS 1.6 real!
 * ============================================================================ */
typedef struct {
    Vec3  p0;         /* inicio superior de la curva */
    Vec3  p1;         /* punto de control que curva la rampa */
    Vec3  p2;         /* final inferior de la curva */
    float half_w;     /* semiancho fino de la rampa */
    float height;     /* altura de la cresta (mas alta = angulo surf mas rapido) */
    ColorRGB left_c;
    ColorRGB right_c;
} CurvedRamp;

#define NUM_RAMPS 10
#define RAMP_SEGS 6

static const CurvedRamp g_ramps[NUM_RAMPS] = {
    /* 1. Entrada recta con leve curva derecha hacia abajo */
    { {  0.0f,  41.0f,  10.0f }, {  1.5f,  34.0f,  36.0f }, {  8.5f,  25.0f,  60.0f }, 2.6f, 4.4f, { 74, 126, 162}, { 50,  88, 118} },
    /* 2. Curva amplia a la derecha descendiendo */
    { { 11.5f,  23.5f,  65.0f }, { 22.0f,  13.0f,  96.0f }, {  8.0f,   1.0f, 126.0f }, 2.7f, 4.6f, { 84, 134, 168}, { 56,  94, 124} },
    /* 3. S-Curve pronunciada hacia la izquierda */
    { {  4.5f,  -0.5f, 131.0f }, {-14.0f, -12.0f, 162.0f }, {-16.5f, -25.0f, 194.0f }, 2.6f, 4.6f, { 92, 140, 174}, { 60,  98, 128} },
    /* 4. Plunge curvo hacia el centro con aceleracion fuerte */
    { {-14.0f, -26.5f, 200.0f }, {-12.0f, -43.0f, 234.0f }, {  4.0f, -56.0f, 266.0f }, 2.8f, 4.8f, { 72, 124, 160}, { 48,  84, 114} },
    /* 5. Curva barrida hacia la derecha */
    { {  7.5f, -57.5f, 272.0f }, { 25.0f, -70.0f, 304.0f }, { 14.0f, -85.0f, 338.0f }, 2.7f, 4.7f, {220, 152,  54}, {168, 108,  32} },
    /* 6 & 7. Doble carril fino y curvado (split) */
    { {  6.0f, -86.5f, 345.0f }, {-10.0f, -98.0f, 376.0f }, {-14.0f,-112.0f, 412.0f }, 2.4f, 4.3f, { 68, 162, 190}, { 42, 118, 144} },
    { { 17.0f, -86.5f, 345.0f }, { 28.0f, -98.0f, 376.0f }, { 14.0f,-112.0f, 412.0f }, 2.4f, 4.3f, {224, 154,  58}, {172, 110,  34} },
    /* 8. Bajada en picado curvada hacia el centro */
    { {  0.0f,-113.0f, 418.0f }, {-16.0f,-128.0f, 452.0f }, { -2.0f,-144.0f, 488.0f }, 2.9f, 4.9f, { 80, 132, 166}, { 54,  92, 122} },
    /* 9. Curva cerrada de salida */
    { {  1.5f,-145.5f, 494.0f }, { 18.0f,-157.0f, 526.0f }, {  4.0f,-168.0f, 558.0f }, 2.8f, 4.7f, { 90, 138, 172}, { 58,  96, 126} },
    /* 10. Rampa fina lanzadora curvada hacia arriba (meta) */
    { {  2.0f,-168.5f, 564.0f }, {  0.0f,-168.0f, 588.0f }, {  0.0f,-156.0f, 612.0f }, 3.1f, 4.4f, {234, 162,  56}, {182, 114,  34} }
};

static inline Vec3 bezier_q(Vec3 p0, Vec3 p1, Vec3 p2, float t) {
    float u = 1.0f - t;
    return v3(u * u * p0.x + 2.0f * u * t * p1.x + t * t * p2.x,
              u * u * p0.y + 2.0f * u * t * p1.y + t * t * p2.y,
              u * u * p0.z + 2.0f * u * t * p1.z + t * t * p2.z);
}

static inline Vec3 bezier_q_tan(Vec3 p0, Vec3 p1, Vec3 p2, float t) {
    float u = 1.0f - t;
    return v3_norm(v3(2.0f * u * (p1.x - p0.x) + 2.0f * t * (p2.x - p1.x),
                      2.0f * u * (p1.y - p0.y) + 2.0f * t * (p2.y - p1.y),
                      2.0f * u * (p1.z - p0.z) + 2.0f * t * (p2.z - p1.z)));
}

/* Planos exactos de colision generados desde las mismas caras de las rampas */
typedef struct {
    Vec3  a, b, c, d;   /* quad inclinado (left o right face) */
    Vec3  center;
    Vec3  normal;       /* normal apuntando hacia afuera/arriba */
    float min_x, max_x, min_y, max_y, min_z, max_z;
    float side_sign;    /* -1 izquierda, +1 derecha */
} SurfFace;

#define MAX_SURF_FACES (NUM_RAMPS * RAMP_SEGS * 2)
static SurfFace g_surf_faces[MAX_SURF_FACES];
static int g_surf_face_count = 0;

static void register_surf_face(Vec3 a, Vec3 b, Vec3 c, Vec3 d, float side_sign) {
    if (g_surf_face_count >= MAX_SURF_FACES) return;
    SurfFace *f = &g_surf_faces[g_surf_face_count++];
    f->a = a; f->b = b; f->c = c; f->d = d;
    f->center = v3_scale(v3_add(v3_add(a, b), v3_add(c, d)), 0.25f);
    Vec3 n = v3_norm(v3_cross(v3_sub(b, a), v3_sub(c, a)));
    if (n.y < 0.0f) n = v3_scale(n, -1.0f);
    f->normal = n;
    f->side_sign = side_sign;

    Vec3 pts[4] = { a, b, c, d };
    f->min_x = f->max_x = a.x;
    f->min_y = f->max_y = a.y;
    f->min_z = f->max_z = a.z;
    for (int i = 1; i < 4; i++) {
        if (pts[i].x < f->min_x) f->min_x = pts[i].x;
        if (pts[i].x > f->max_x) f->max_x = pts[i].x;
        if (pts[i].y < f->min_y) f->min_y = pts[i].y;
        if (pts[i].y > f->max_y) f->max_y = pts[i].y;
        if (pts[i].z < f->min_z) f->min_z = pts[i].z;
        if (pts[i].z > f->max_z) f->max_z = pts[i].z;
    }
}

static Tri3D g_world_tris[MAX_WORLD_TRIS];
static int g_world_tri_count = 0;

static void add_tri(Vec3 a, Vec3 b, Vec3 c, ColorRGB col, unsigned char emissive) {
    if (g_world_tri_count >= MAX_WORLD_TRIS) return;
    g_world_tris[g_world_tri_count].v0 = a;
    g_world_tris[g_world_tri_count].v1 = b;
    g_world_tris[g_world_tri_count].v2 = c;
    g_world_tris[g_world_tri_count].c = col;
    g_world_tris[g_world_tri_count].emissive = emissive;
    g_world_tri_count++;
}

static void add_quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d, ColorRGB col, unsigned char emissive) {
    add_tri(a, b, c, col, emissive);
    add_tri(a, c, d, col, emissive);
}

static void add_box_world(Vec3 center, Vec3 half, ColorRGB top_c, ColorRGB side_c) {
    Vec3 p0 = v3(center.x - half.x, center.y + half.y, center.z - half.z);
    Vec3 p1 = v3(center.x + half.x, center.y + half.y, center.z - half.z);
    Vec3 p2 = v3(center.x + half.x, center.y + half.y, center.z + half.z);
    Vec3 p3 = v3(center.x - half.x, center.y + half.y, center.z + half.z);
    Vec3 b0 = v3(center.x - half.x, center.y - half.y, center.z - half.z);
    Vec3 b1 = v3(center.x + half.x, center.y - half.y, center.z - half.z);
    Vec3 b2 = v3(center.x + half.x, center.y - half.y, center.z + half.z);
    Vec3 b3 = v3(center.x - half.x, center.y - half.y, center.z + half.z);

    add_quad(p0, p1, p2, p3, top_c, 0);
    add_quad(b0, b3, b2, b1, side_c, 0);
    add_quad(b0, b1, p1, p0, side_c, 0);
    add_quad(b2, b3, p3, p2, side_c, 0);
    add_quad(b3, b0, p0, p3, side_c, 0);
    add_quad(b1, b2, p2, p1, side_c, 0);
}

/* Aqui luego puedes reemplazar build_surf_world() por tu loader de .OBJ */
static void build_surf_world(void) {
    g_world_tri_count = 0;
    g_surf_face_count = 0;

    ColorRGB deck_top  = { 86,  96, 110 };
    ColorRGB deck_side = { 46,  54,  66 };
    ColorRGB rail_col  = {238, 162,  52 };
    ColorRGB spine_col = { 28,  36,  46 };
    ColorRGB trim_cyan = { 62, 206, 232 };
    ColorRGB cloud_c   = {228, 238, 248 };
    Vec3 up = v3(0.0f, 1.0f, 0.0f);

    /* Plataforma inicial en lo alto del cielo */
    add_box_world(v3(0.0f, 43.0f, 1.0f), v3(6.5f, 0.8f, 7.5f), deck_top, deck_side);
    add_box_world(v3(-6.2f, 44.2f, 1.0f), v3(0.3f, 0.6f, 7.2f), rail_col, deck_side);
    add_box_world(v3( 6.2f, 44.2f, 1.0f), v3(0.3f, 0.6f, 7.2f), rail_col, deck_side);

    /* 10 rampas finas y curvadas (Bezier) descendentes */
    for (int i = 0; i < NUM_RAMPS; i++) {
        const CurvedRamp *r = &g_ramps[i];
        ColorRGB ridge_c = (i == 4 || i == 6 || i == 9) ? rail_col : trim_cyan;

        for (int s = 0; s < RAMP_SEGS; s++) {
            float t0 = (float)s / (float)RAMP_SEGS;
            float t1 = (float)(s + 1) / (float)RAMP_SEGS;

            Vec3 pA = bezier_q(r->p0, r->p1, r->p2, t0);
            Vec3 pB = bezier_q(r->p0, r->p1, r->p2, t1);
            Vec3 tanA = bezier_q_tan(r->p0, r->p1, r->p2, t0);
            Vec3 tanB = bezier_q_tan(r->p0, r->p1, r->p2, t1);

            /* Semiancho y peralte fino para look razor-blade surf */
            Vec3 rightA = v3_norm(v3_cross(up, tanA));
            Vec3 rightB = v3_norm(v3_cross(up, tanB));

            Vec3 sL = v3_add(pA, v3_scale(rightA, -r->half_w));
            Vec3 sR = v3_add(pA, v3_scale(rightA,  r->half_w));
            Vec3 sT = v3_add(pA, v3_scale(up,      r->height));

            Vec3 eL = v3_add(pB, v3_scale(rightB, -r->half_w));
            Vec3 eR = v3_add(pB, v3_scale(rightB,  r->half_w));
            Vec3 eT = v3_add(pB, v3_scale(up,      r->height));

            /* Caras laterales afiladas (para deslizar estilo CS 1.6) */
            add_quad(sL, sT, eT, eL, r->left_c, 0);
            add_quad(sT, sR, eR, eT, r->right_c, 0);
            add_quad(sR, sL, eL, eR, spine_col, 0);

            register_surf_face(sL, sT, eT, eL, -1.0f);
            register_surf_face(sT, sR, eR, eT,  1.0f);

            if (s == 0) add_tri(sL, sR, sT, spine_col, 0);
            if (s == RAMP_SEGS - 1) add_tri(eR, eL, eT, spine_col, 0);

            /* Filo superior fino brillante (guia visual de la curva) */
            Vec3 oT = v3_scale(up, 0.10f);
            Vec3 oWA = v3_scale(rightA, 0.12f);
            Vec3 oWB = v3_scale(rightB, 0.12f);
            add_quad(v3_add(v3_sub(sT, oWA), oT), v3_add(v3_add(sT, oWA), oT),
                     v3_add(v3_add(eT, oWB), oT), v3_add(v3_sub(eT, oWB), oT),
                     ridge_c, 1);
        }
    }

    /* Plataforma de llegada (meta -> auto respawn) */
    add_box_world(v3(0.0f, -153.5f, 636.0f), v3(18.0f, 1.2f, 18.0f), deck_top, deck_side);
    add_box_world(v3(0.0f, -152.1f, 636.0f), v3(4.8f, 0.25f, 4.8f), rail_col, deck_side);

    /* Nubes low-poly flotantes alrededor del descenso curvo */
    const Vec3 clouds[10] = {
        {-36.0f,  26.0f,  60.0f}, { 44.0f,  12.0f, 110.0f},
        {-48.0f, -18.0f, 175.0f}, { 48.0f, -40.0f, 240.0f},
        {-42.0f, -72.0f, 320.0f}, { 50.0f, -96.0f, 385.0f},
        {-52.0f,-124.0f, 460.0f}, { 48.0f,-142.0f, 520.0f},
        {-30.0f,  38.0f, 160.0f}, { 38.0f, -20.0f, 310.0f}
    };
    ColorRGB cloud_side = {192, 210, 228};
    for (int i = 0; i < 10; i++) {
        add_box_world(clouds[i], v3(12.0f + (i % 3) * 3.0f, 2.0f, 7.5f), cloud_c, cloud_side);
    }
}

/* ============================================================================
 * Viewmodel Puro en Codigo C: Manos tacticas + dedos + Karambit plateado
 * ============================================================================ */
typedef struct {
    Vec3  offset;
    float pitch, yaw, roll;
} VMTransform;

static Vec3 vm_apply(Vec3 p, const VMTransform *t) {
    p = v3_rot_z(p, t->roll);
    p = v3_rot_x(p, t->pitch);
    p = v3_rot_y(p, t->yaw);
    return v3_add(p, t->offset);
}

static qword_t *emit_vm_tri(qword_t *q, Vec3 a, Vec3 b, Vec3 c,
                            const VMTransform *t, ColorRGB col, int emissive) {
    Vec3 wa = vm_apply(a, t);
    Vec3 wb = vm_apply(b, t);
    Vec3 wc = vm_apply(c, t);

    float shade = 1.0f;
    if (!emissive) {
        Vec3 n = v3_norm(v3_cross(v3_sub(wb, wa), v3_sub(wc, wa)));
        Vec3 sun = v3_norm(v3(0.45f, 0.78f, -0.44f));
        float ndl = v3_dot(n, sun);
        if (ndl < 0.0f) ndl = -ndl * 0.35f; /* bounce suave */
        float hemi = 0.5f + 0.5f * n.y;
        shade = 0.42f + 0.46f * ndl + 0.20f * hemi;
    }
    return emit_cam_tri(q, wa, wb, wc, col, shade, 1, 1);
}

static qword_t *emit_vm_quad(qword_t *q, Vec3 a, Vec3 b, Vec3 c, Vec3 d,
                             const VMTransform *t, ColorRGB col, int emissive) {
    q = emit_vm_tri(q, a, b, c, t, col, emissive);
    q = emit_vm_tri(q, a, c, d, t, col, emissive);
    return q;
}

/* ============================================================================
 * Manos tacticas + Dedos articulados + KARAMBIT PLATEADO FACETADO (PS2 C99)
 * Gemelo low-poly exacto de la foto de referencia (~480 tris -> 60 FPS fijos).
 * ============================================================================ */
static qword_t *emit_vm_box(qword_t *q, Vec3 center, Vec3 half, Vec3 rot,
                            const VMTransform *t, ColorRGB col_top, ColorRGB col_side) {
    Vec3 c[8] = {
        v3(-half.x,  half.y, -half.z), v3( half.x,  half.y, -half.z),
        v3( half.x,  half.y,  half.z), v3(-half.x,  half.y,  half.z),
        v3(-half.x, -half.y, -half.z), v3( half.x, -half.y, -half.z),
        v3( half.x, -half.y,  half.z), v3(-half.x, -half.y,  half.z)
    };
    for (int i = 0; i < 8; i++) {
        c[i] = v3_rot_z(c[i], rot.z);
        c[i] = v3_rot_x(c[i], rot.x);
        c[i] = v3_rot_y(c[i], rot.y);
        c[i] = v3_add(c[i], center);
    }
    q = emit_vm_quad(q, c[0], c[1], c[2], c[3], t, col_top, 0);
    q = emit_vm_quad(q, c[5], c[4], c[7], c[6], t, col_side, 0);
    q = emit_vm_quad(q, c[4], c[5], c[1], c[0], t, col_side, 0);
    q = emit_vm_quad(q, c[6], c[7], c[3], c[2], t, col_side, 0);
    q = emit_vm_quad(q, c[7], c[4], c[0], c[3], t, col_side, 0);
    q = emit_vm_quad(q, c[5], c[6], c[2], c[1], t, col_side, 0);
    return q;
}

static qword_t *emit_vm_seg(qword_t *q, Vec3 a, Vec3 b, float w, float h,
                            const VMTransform *t, ColorRGB col_top, ColorRGB col_side,
                            int add_pad, ColorRGB pad_col) {
    Vec3 d = v3_sub(b, a);
    float len = sqrtf(v3_dot(d, d));
    if (len < 0.001f) return q;
    Vec3 dir = v3_scale(d, 1.0f / len);
    Vec3 up = fabsf(dir.y) > 0.9f ? v3(0.0f, 0.0f, 1.0f) : v3(0.0f, 1.0f, 0.0f);
    Vec3 rx = v3_norm(v3_cross(up, dir));
    Vec3 ry = v3_cross(dir, rx);

    Vec3 a0 = v3_add(v3_add(a, v3_scale(rx, -w)), v3_scale(ry,  h));
    Vec3 a1 = v3_add(v3_add(a, v3_scale(rx,  w)), v3_scale(ry,  h));
    Vec3 a2 = v3_add(v3_add(a, v3_scale(rx,  w)), v3_scale(ry, -h));
    Vec3 a3 = v3_add(v3_add(a, v3_scale(rx, -w)), v3_scale(ry, -h));

    Vec3 b0 = v3_add(v3_add(b, v3_scale(rx, -w * 0.88f)), v3_scale(ry,  h * 0.88f));
    Vec3 b1 = v3_add(v3_add(b, v3_scale(rx,  w * 0.88f)), v3_scale(ry,  h * 0.88f));
    Vec3 b2 = v3_add(v3_add(b, v3_scale(rx,  w * 0.88f)), v3_scale(ry, -h * 0.88f));
    Vec3 b3 = v3_add(v3_add(b, v3_scale(rx, -w * 0.88f)), v3_scale(ry, -h * 0.88f));

    q = emit_vm_quad(q, a0, a1, b1, b0, t, col_top, 0);
    q = emit_vm_quad(q, a2, a3, b3, b2, t, col_side, 0);
    q = emit_vm_quad(q, a1, a2, b2, b1, t, col_side, 0);
    q = emit_vm_quad(q, a3, a0, b0, b3, t, col_side, 0);
    q = emit_vm_quad(q, b0, b1, b2, b3, t, col_top, 0);

    if (add_pad) {
        Vec3 pm = v3_add(v3_scale(v3_add(a, b), 0.5f), v3_scale(ry, h * 1.15f));
        Vec3 p0 = v3_add(v3_add(pm, v3_scale(rx, -w * 0.72f)), v3_scale(dir, -len * 0.24f));
        Vec3 p1 = v3_add(v3_add(pm, v3_scale(rx,  w * 0.72f)), v3_scale(dir, -len * 0.24f));
        Vec3 p2 = v3_add(v3_add(pm, v3_scale(rx,  w * 0.72f)), v3_scale(dir,  len * 0.24f));
        Vec3 p3 = v3_add(v3_add(pm, v3_scale(rx, -w * 0.72f)), v3_scale(dir,  len * 0.24f));
        q = emit_vm_quad(q, p0, p1, p2, p3, t, pad_col, 0);
    }
    return q;
}

static qword_t *emit_vm_finger(qword_t *q, Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3,
                               float r, const VMTransform *t,
                               ColorRGB glove, ColorRGB pad, ColorRGB armor, int armored) {
    q = emit_vm_seg(q, p0, p1, r, r * 0.85f, t, glove, glove, armored, armor);
    q = emit_vm_seg(q, p1, p2, r * 0.88f, r * 0.76f, t, glove, glove, armored, armor);
    q = emit_vm_seg(q, p2, p3, r * 0.78f, r * 0.68f, t, pad, glove, 0, armor);
    return q;
}

static qword_t *emit_glove_base(qword_t *q, int is_right, const VMTransform *t) {
    float s = is_right ? 1.0f : -1.0f;
    ColorRGB sleeve_c  = {  56,  65,  77 }; /* manga azul pizarra */
    ColorRGB cuff_c    = {  69,  79,  93 }; /* puno doblado */
    ColorRGB glove_c   = {  61,  66,  57 }; /* guante oliva-carbon */
    ColorRGB glove_dk  = {  38,  42,  35 }; /* costuras / malla oscura */
    ColorRGB pad_c     = {  79,  85,  73 }; /* correa / refuerzo verde */
    ColorRGB knuckle_c = {  59,  63,  61 }; /* protector duro nudillos */

    /* Manga + puno doblado saliendo de las esquinas inferiores */
    q = emit_vm_seg(q, v3(s * 0.06f, -0.04f, -0.12f), v3(s * 0.24f, -0.16f, -0.39f),
                    0.064f, 0.052f, t, sleeve_c, glove_dk, 0, knuckle_c);
    q = emit_vm_seg(q, v3(s * 0.03f, -0.02f, -0.07f), v3(s * 0.09f, -0.06f, -0.15f),
                    0.058f, 0.046f, t, cuff_c, sleeve_c, 0, knuckle_c);

    /* Palma / dorso del guante oliva + correa velcro */
    q = emit_vm_box(q, v3(0.0f, -0.004f, -0.012f), v3(0.057f, 0.021f, 0.056f),
                    v3(-0.08f, -s * 0.14f, -s * 0.12f), t, glove_c, glove_dk);
    q = emit_vm_box(q, v3(s * 0.008f, 0.015f, -0.048f), v3(0.053f, 0.009f, 0.017f),
                    v3(-0.12f, -s * 0.14f, -s * 0.10f), t, pad_c, glove_dk);

    /* Carcasa dura de 4 nudillos */
    q = emit_vm_box(q, v3(-s * 0.004f, 0.020f, 0.024f), v3(0.056f, 0.012f, 0.022f),
                    v3(-0.12f, -s * 0.12f, -s * 0.10f), t, knuckle_c, glove_dk);
    for (int i = 0; i < 4; i++) {
        float hx = -0.040f + (float)i * 0.0265f;
        float hy = (i == 1 || i == 2) ? 0.029f : 0.025f;
        q = emit_vm_box(q, v3(hx, hy, 0.026f), v3(0.011f, 0.009f, 0.014f),
                        v3(0.0f, 0.0f, 0.0f), t, knuckle_c, glove_c);
    }
    return q;
}

static Vec3 vm_rot_ring(Vec3 p, float rx, float ry, float ang_z) {
    p.x -= rx;
    p.y -= ry;
    p = v3_rot_z(p, ang_z);
    p.x += rx;
    p.y += ry;
    return p;
}

static qword_t *emit_vm_tri_ring(qword_t *q, Vec3 a, Vec3 b, Vec3 c,
                                 float rx, float ry, float spin_z,
                                 const VMTransform *t, ColorRGB col) {
    return emit_vm_tri(q,
                       vm_rot_ring(a, rx, ry, spin_z),
                       vm_rot_ring(b, rx, ry, spin_z),
                       vm_rot_ring(c, rx, ry, spin_z),
                       t, col, 0);
}

static qword_t *emit_vm_quad_ring(qword_t *q, Vec3 a, Vec3 b, Vec3 c, Vec3 d,
                                  float rx, float ry, float spin_z,
                                  const VMTransform *t, ColorRGB col) {
    q = emit_vm_tri_ring(q, a, b, c, rx, ry, spin_z, t, col);
    q = emit_vm_tri_ring(q, a, c, d, rx, ry, spin_z, t, col);
    return q;
}

static qword_t *render_knife_and_hands(qword_t *q, float time_s, float speed,
                                       float bank, float yaw_lag,
                                       float slash_t, float inspect_t) {
    ColorRGB glove_c   = {  61,  66,  57 };
    ColorRGB pad_c     = {  79,  85,  73 };
    ColorRGB armor_c   = {  59,  63,  61 };
    ColorRGB blade_lt  = { 226, 232, 238 }; /* faceta plateada clara */
    ColorRGB blade_mid = { 178, 188, 198 }; /* faceta gris satinada */
    ColorRGB blade_dk  = { 108, 118, 128 }; /* bisel oscuro */
    ColorRGB edge_hi   = { 244, 248, 252 }; /* filo brillante */
    ColorRGB grip_c    = {  48,  52,  56 }; /* mango oscuro */
    ColorRGB ring_c    = { 114, 122, 132 }; /* anillo octogonal */

    float bob_x = sinf(time_s * 1.9f) * 0.006f + clampf(yaw_lag * 0.014f, -0.022f, 0.022f);
    float bob_y = cosf(time_s * 3.8f) * 0.005f - clampf(speed * 0.00024f, 0.0f, 0.018f);
    float slash_ang = sinf(slash_t * PI_F);
    float insp_ease = sinf(inspect_t * PI_F);
    float spin_z = inspect_t * (PI_F * 2.0f) + slash_ang * 0.35f;

    /* --- MANO IZQUIERDA (abierta alcanzando hacia el centro-derecha) --- */
    VMTransform lt;
    lt.offset = v3(-0.255f + bob_x * 0.8f + insp_ease * 0.04f,
                   -0.195f + bob_y + insp_ease * 0.03f,
                    0.57f - insp_ease * 0.02f);
    lt.pitch = -0.18f - insp_ease * 0.08f;
    lt.yaw   =  0.16f - insp_ease * 0.12f;
    lt.roll  = -0.06f + bank * 0.18f;

    q = emit_glove_base(q, 0, &lt);
    /* 4 dedos articulados + pulgar abierto (Z invertido respecto a Three.js!) */
    q = emit_vm_finger(q, v3( 0.038f, 0.012f, 0.042f), v3( 0.082f, 0.020f, 0.072f),
                          v3( 0.124f, 0.014f, 0.094f), v3( 0.156f, 0.000f, 0.108f),
                          0.0135f, &lt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3( 0.018f, 0.012f, 0.048f), v3( 0.056f, 0.012f, 0.084f),
                          v3( 0.094f, 0.002f, 0.108f), v3( 0.124f,-0.015f, 0.122f),
                          0.0138f, &lt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3(-0.006f, 0.008f, 0.048f), v3( 0.028f, 0.004f, 0.082f),
                          v3( 0.062f,-0.009f, 0.104f), v3( 0.088f,-0.026f, 0.116f),
                          0.0128f, &lt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3(-0.030f, 0.002f, 0.044f), v3( 0.000f,-0.006f, 0.072f),
                          v3( 0.028f,-0.020f, 0.090f), v3( 0.050f,-0.034f, 0.100f),
                          0.0112f, &lt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3( 0.046f,-0.016f,-0.016f), v3( 0.086f,-0.040f, 0.004f),
                          v3( 0.122f,-0.054f, 0.026f), v3( 0.148f,-0.056f, 0.044f),
                          0.0162f, &lt, glove_c, pad_c, armor_c, 0);

    /* --- MANO DERECHA (puno cerrado sosteniendo el Karambit) --- */
    VMTransform rt;
    rt.offset = v3( 0.195f + bob_x - slash_ang * 0.12f - insp_ease * 0.04f,
                   -0.190f + bob_y + slash_ang * 0.05f + insp_ease * 0.05f,
                    0.55f - slash_ang * 0.05f - insp_ease * 0.03f);
    rt.pitch = -0.16f + slash_ang * 0.38f - insp_ease * 0.10f;
    rt.yaw   = -0.10f - slash_ang * 0.45f - insp_ease * 0.16f;
    rt.roll  =  0.04f + bank * 0.22f - slash_ang * 0.42f;

    q = emit_glove_base(q, 1, &rt);
    q = emit_vm_finger(q, v3(-0.040f, 0.014f, 0.040f), v3(-0.064f, 0.008f, 0.074f),
                          v3(-0.068f,-0.022f, 0.086f), v3(-0.052f,-0.048f, 0.064f),
                          0.0142f, &rt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3(-0.014f, 0.014f, 0.046f), v3(-0.032f, 0.005f, 0.082f),
                          v3(-0.032f,-0.026f, 0.092f), v3(-0.018f,-0.052f, 0.066f),
                          0.0144f, &rt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3( 0.014f, 0.010f, 0.046f), v3( 0.000f,-0.002f, 0.080f),
                          v3( 0.000f,-0.032f, 0.088f), v3( 0.012f,-0.056f, 0.062f),
                          0.0136f, &rt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3( 0.040f, 0.002f, 0.040f), v3( 0.032f,-0.012f, 0.070f),
                          v3( 0.032f,-0.038f, 0.076f), v3( 0.040f,-0.058f, 0.054f),
                          0.0120f, &rt, glove_c, pad_c, armor_c, 1);
    q = emit_vm_finger(q, v3(-0.046f,-0.022f,-0.012f), v3(-0.078f,-0.042f, 0.018f),
                          v3(-0.074f,-0.058f, 0.048f), v3(-0.046f,-0.060f, 0.062f),
                          0.0160f, &rt, glove_c, pad_c, armor_c, 0);

    /* --- KARAMBIT PLATEADO FACETADO (anillo octogonal IZQ, garra DER-ARRIBA) --- */
    {
        const float RX = -0.105f, RY = -0.012f, KZ = 0.056f;
        /* 1. Anillo octogonal afilado */
        const float r_in = 0.026f, r_out = 0.046f, hz = 0.009f;
        for (int i = 0; i < 8; i++) {
            float a0 = ((float)i / 8.0f) * PI_F * 2.0f + PI_F / 8.0f;
            float a1 = ((float)(i + 1) / 8.0f) * PI_F * 2.0f + PI_F / 8.0f;
            float c0 = cosf(a0), s0 = sinf(a0), c1 = cosf(a1), s1 = sinf(a1);
            Vec3 i0f = v3(RX + c0 * r_in,  RY + s0 * r_in,  KZ - hz);
            Vec3 i1f = v3(RX + c1 * r_in,  RY + s1 * r_in,  KZ - hz);
            Vec3 o0f = v3(RX + c0 * r_out, RY + s0 * r_out, KZ - hz);
            Vec3 o1f = v3(RX + c1 * r_out, RY + s1 * r_out, KZ - hz);
            Vec3 o0b = v3(o0f.x, o0f.y, KZ + hz);
            Vec3 o1b = v3(o1f.x, o1f.y, KZ + hz);
            q = emit_vm_quad_ring(q, i0f, o0f, o1f, i1f, RX, RY, spin_z, &rt, ring_c);
            q = emit_vm_quad_ring(q, o0f, o0b, o1b, o1f, RX, RY, spin_z, &rt, blade_dk);
        }

        /* 2. Mango oscuro y virola acanalada saliendo a la derecha del puno */
        q = emit_vm_quad_ring(q, v3(-0.082f, -0.044f, KZ - 0.011f), v3(0.095f, -0.036f, KZ - 0.011f),
                              v3(0.095f,  0.008f, KZ - 0.011f), v3(-0.082f, 0.000f, KZ - 0.011f),
                              RX, RY, spin_z, &rt, grip_c);
        q = emit_vm_quad_ring(q, v3(0.056f, -0.048f, KZ - 0.012f), v3(0.112f, -0.038f, KZ - 0.012f),
                              v3(0.104f,  0.018f, KZ - 0.012f), v3(0.052f,  0.006f, KZ - 0.012f),
                              RX, RY, spin_z, &rt, grip_c);

        /* 3. Hoja curva plateada/gris con facetas en diamante (identica a la foto!) */
        const float bo[6][2] = {
            {0.095f,-0.042f}, {0.145f,-0.044f}, {0.194f,-0.026f},
            {0.232f, 0.010f}, {0.252f, 0.062f}, {0.246f, 0.118f}
        };
        const float bi[6][2] = {
            {0.092f, 0.012f}, {0.132f, 0.006f}, {0.168f, 0.016f},
            {0.196f, 0.042f}, {0.214f, 0.082f}, {0.220f, 0.122f}
        };
        const Vec3 tip = v3(0.216f, 0.166f, KZ);

        for (int i = 0; i < 5; i++) {
            float z0 = 0.009f * (1.0f - (float)i * 0.10f);
            float z1 = 0.009f * (1.0f - (float)(i + 1) * 0.10f);
            Vec3 o0 = v3(bo[i][0],   bo[i][1],   KZ);
            Vec3 o1 = v3(bo[i+1][0], bo[i+1][1], KZ);
            Vec3 n0 = v3(bi[i][0],   bi[i][1],   KZ);
            Vec3 n1 = v3(bi[i+1][0], bi[i+1][1], KZ);
            Vec3 r0 = v3(o0.x * 0.52f + n0.x * 0.48f, o0.y * 0.52f + n0.y * 0.48f, KZ - z0);
            Vec3 r1 = v3(o1.x * 0.52f + n1.x * 0.48f, o1.y * 0.52f + n1.y * 0.48f, KZ - z1);

            ColorRGB ca = (i % 2 == 0) ? blade_lt : blade_mid;
            ColorRGB cb = (i % 2 == 0) ? blade_mid : blade_lt;
            ColorRGB ce = (i >= 2) ? edge_hi : blade_dk;

            q = emit_vm_tri_ring(q, r0, r1, n1, RX, RY, spin_z, &rt, ca);
            q = emit_vm_tri_ring(q, r0, n1, n0, RX, RY, spin_z, &rt, cb);
            q = emit_vm_quad_ring(q, o0, o1, r1, r0, RX, RY, spin_z, &rt, ce);
        }
        Vec3 oL = v3(bo[5][0], bo[5][1], KZ);
        Vec3 nL = v3(bi[5][0], bi[5][1], KZ);
        Vec3 rL = v3(oL.x * 0.52f + nL.x * 0.48f, oL.y * 0.52f + nL.y * 0.48f, KZ - 0.004f);
        q = emit_vm_tri_ring(q, oL, tip, rL, RX, RY, spin_z, &rt, edge_hi);
        q = emit_vm_tri_ring(q, rL, tip, nL, RX, RY, spin_z, &rt, blade_lt);
    }

    return q;
}

/* ============================================================================
 * DualShock 2 (libpad no-bloqueante, seguro para PS2 fisica via uLaunchELF)
 * ============================================================================ */
static char g_pad_buf[256] __attribute__((aligned(64)));
static int  g_pad_ready = 0;
static int  g_pad_mode_set = 0;

typedef struct {
    float lx, ly; /* -1..1 */
    float rx, ry; /* -1..1 */
    u32   held;
    u32   pressed;
} PadInput;

static u32 g_prev_btns = 0;

static void init_ps2_pad(void) {
    SifLoadModule("rom0:SIO2MAN", 0, NULL);
    SifLoadModule("rom0:PADMAN", 0, NULL);
    padInit(0);
    padPortOpen(0, 0, g_pad_buf);
}

static float norm_stick(unsigned char v) {
    float f = ((float)v - 127.5f) / 127.5f;
    if (fabsf(f) < 0.14f) return 0.0f;
    return f;
}

static void poll_ps2_pad(PadInput *in) {
    struct padButtonStatus btns;
    memset(in, 0, sizeof(*in));

    int state = padGetState(0, 0);
    if (state != PAD_STATE_STABLE && state != PAD_STATE_FINDCTP1) {
        g_pad_ready = 0;
        g_pad_mode_set = 0;
        return;
    }

    if (!g_pad_mode_set) {
        padSetMainMode(0, 0, PAD_MMODE_DUALSHOCK, PAD_MMODE_LOCK);
        g_pad_mode_set = 1;
        return;
    }

    g_pad_ready = 1;
    if (padRead(0, 0, &btns) != 0) {
        u32 paddata = 0xFFFFU ^ (u32)btns.btns;
        in->held = paddata;
        in->pressed = paddata & (~g_prev_btns);
        g_prev_btns = paddata;
        in->lx = norm_stick(btns.ljoy_h);
        in->ly = norm_stick(btns.ljoy_v);
        in->rx = norm_stick(btns.rjoy_h);
        in->ry = norm_stick(btns.rjoy_v);
    }
}

/* ============================================================================
 * Motor autentico Half-Life / CS 1.6 GoldSrc (pm_shared.c) — SIN DEMO
 *  - Tickrate fijo 100 Hz (HL_FIXED_DT = 0.01s) + interpolacion suave
 *  - PM_StartGravity / PM_FinishGravity (gravedad dividida -> surf sedoso!)
 *  - PM_FlyMove con hasta 4 planos de colision + crease slide (cruz de normales)
 *  - PM_AirAccelerate (sv_airaccelerate 100, cap 30 u/s) + PM_Friction
 * ============================================================================ */
#define HL_FIXED_DT       0.01f  /* 100 Hz exacto de surf CS 1.6 */
#define HL_GRAVITY       24.0f   /* ~800 u/s^2 escalado al mundo */
#define HL_MAXSPEED      30.0f   /* ~320 u/s */
#define HL_AIR_WISHCAP    3.0f   /* ~30 u/s cap de GoldSrc */
#define HL_AIR_ACCEL    100.0f   /* sv_airaccelerate 100 */
#define HL_GROUND_ACCEL  10.0f   /* sv_accelerate 10 */
#define HL_FRICTION       4.0f   /* sv_friction 4 */
#define HL_STOPSPEED      9.0f   /* sv_stopspeed 100 */
#define HL_JUMP_SPEED    11.4f
#define HL_SURF_MAX_NY    0.70f  /* > 45 deg => desliza sin friccion */
#define HL_OVERCLIP       1.001f
#define PLAYER_RADIUS     1.15f
#define MAX_BUMP_PLANES   4

static Vec3 pm_clip_velocity(Vec3 in, Vec3 normal, float overbounce) {
    float backoff = v3_dot(in, normal) * overbounce;
    Vec3 out = v3_sub(in, v3_scale(normal, backoff));
    if (out.x > -0.01f && out.x < 0.01f) out.x = 0.0f;
    if (out.y > -0.01f && out.y < 0.01f) out.y = 0.0f;
    if (out.z > -0.01f && out.z < 0.01f) out.z = 0.0f;
    return out;
}

static Vec3 pm_air_accelerate(Vec3 vel, Vec3 wishdir, float wishspeed, float accel, float dt) {
    float wishspd = wishspeed;
    if (wishspd > HL_AIR_WISHCAP) wishspd = HL_AIR_WISHCAP;
    float currentspeed = v3_dot(vel, wishdir);
    float addspeed = wishspd - currentspeed;
    if (addspeed <= 0.0f) return vel;
    float accelspeed = accel * wishspeed * dt;
    if (accelspeed > addspeed) accelspeed = addspeed;
    return v3_add(vel, v3_scale(wishdir, accelspeed));
}

static Vec3 pm_friction(Vec3 vel, float dt) {
    float spd = sqrtf(vel.x * vel.x + vel.z * vel.z);
    if (spd < 0.1f) { vel.x = 0.0f; vel.z = 0.0f; return vel; }
    float control = spd < HL_STOPSPEED ? HL_STOPSPEED : spd;
    float drop = control * HL_FRICTION * dt;
    float newspd = spd - drop;
    if (newspd < 0.0f) newspd = 0.0f;
    float k = newspd / spd;
    vel.x *= k;
    vel.z *= k;
    return vel;
}

static float point_dist_face(Vec3 p, const SurfFace *f) {
    return v3_dot(v3_sub(p, f->center), f->normal);
}

static int point_near_tri(Vec3 p, Vec3 a, Vec3 b, Vec3 c, Vec3 n) {
    Vec3 e0 = v3_sub(b, a), p0 = v3_sub(p, a);
    Vec3 e1 = v3_sub(c, b), p1 = v3_sub(p, b);
    Vec3 e2 = v3_sub(a, c), p2 = v3_sub(p, c);
    float eps = -0.35f;
    if (v3_dot(v3_cross(e0, p0), n) < eps) return 0;
    if (v3_dot(v3_cross(e1, p1), n) < eps) return 0;
    if (v3_dot(v3_cross(e2, p2), n) < eps) return 0;
    return 1;
}

static int point_near_surf_face(Vec3 p, const SurfFace *f) {
    Vec3 q = v3_sub(p, v3_scale(f->normal, point_dist_face(p, f)));
    Vec3 n1 = v3_cross(v3_sub(f->b, f->a), v3_sub(f->c, f->a));
    if (v3_dot(n1, f->normal) < 0.0f) n1 = v3_scale(n1, -1.0f);
    if (point_near_tri(q, f->a, f->b, f->c, n1)) return 1;
    if (point_near_tri(q, f->a, f->c, f->d, n1)) return 1;
    return 0;
}

typedef struct {
    Vec3  pos;
    Vec3  prev_pos;
    Vec3  render_pos;
    Vec3  vel;
    float yaw, yaw_target, yaw_lag;
    float pitch, pitch_target;
    float bank;
    float accum;
    int   grounded;
    int   on_ramp;
    float slash_t;
    float inspect_t;
    float respawn_flash;
} Player;

static void reset_player(Player *p) {
    p->pos = v3(0.0f, 46.2f, 2.0f);
    p->prev_pos = p->pos;
    p->render_pos = p->pos;
    p->vel = v3(0.0f, 0.0f, 0.0f);
    p->yaw = 0.0f;
    p->yaw_target = 0.0f;
    p->yaw_lag = 0.0f;
    p->pitch = -0.22f;
    p->pitch_target = -0.22f;
    p->bank = 0.0f;
    p->accum = 0.0f;
    p->grounded = 1;
    p->on_ramp = 0;
    p->slash_t = 0.0f;
    p->inspect_t = 0.0f;
    p->respawn_flash = 0.70f;
}

static void pm_step_100hz(Player *p, const PadInput *in, float dt) {
    Vec3 fwd   = v3(sinf(p->yaw), 0.0f, cosf(p->yaw));
    Vec3 right = v3(cosf(p->yaw), 0.0f, -sinf(p->yaw));
    float move_f = -in->ly;
    float move_s =  in->lx;
    if (in->held & PAD_UP)   move_f += 1.0f;
    if (in->held & PAD_DOWN) move_f -= 1.0f;

    Vec3 wishvel = v3_add(v3_scale(fwd, move_f), v3_scale(right, move_s));
    float wishmag = sqrtf(v3_dot(wishvel, wishvel));
    Vec3 wishdir = wishmag > 0.001f ? v3_scale(wishvel, 1.0f / wishmag) : v3(0.0f, 0.0f, 0.0f);
    float wishspeed = clampf(wishmag, 0.0f, 1.0f) * HL_MAXSPEED;

    /* PM_StartGravity (mitad de gravedad antes del movimiento!) */
    p->vel.y -= HL_GRAVITY * 0.5f * dt;

    if (p->grounded) {
        p->vel = pm_friction(p->vel, dt);
        float addspeed = wishspeed - v3_dot(p->vel, wishdir);
        if (addspeed > 0.0f) {
            float acc = HL_GROUND_ACCEL * wishspeed * dt;
            if (acc > addspeed) acc = addspeed;
            p->vel = v3_add(p->vel, v3_scale(wishdir, acc));
        }
        /* Mantener X presionado = auto-bhop suave CS 1.6 */
        if (in->held & PAD_CROSS) {
            p->vel.y = HL_JUMP_SPEED;
            p->grounded = 0;
        }
    } else if (wishmag > 0.001f) {
        /* sv_airaccelerate 100 sin friccion */
        p->vel = pm_air_accelerate(p->vel, wishdir, wishspeed, HL_AIR_ACCEL, dt);
    }

    float spd = sqrtf(v3_dot(p->vel, p->vel));
    if (spd > 135.0f) p->vel = v3_scale(p->vel, 135.0f / spd);

    /* PM_FlyMove con hasta 4 planos de colision + crease slide */
    Vec3 planes[MAX_BUMP_PLANES];
    int num_planes = 0;
    p->grounded = 0;
    p->on_ramp = 0;
    float target_bank = 0.0f;

    p->pos = v3_add(p->pos, v3_scale(p->vel, dt));

    /* Plataforma inicial */
    if (p->pos.z >= -6.5f && p->pos.z <= 8.5f && fabsf(p->pos.x) <= 6.8f &&
        p->pos.y <= 46.2f && p->pos.y >= 42.0f && p->vel.y <= 0.0f) {
        p->pos.y = 46.2f;
        p->vel.y = 0.0f;
        p->grounded = 1;
        planes[num_planes++] = v3(0.0f, 1.0f, 0.0f);
    }

    /* Resolver todas las caras de las rampas curvas sin enganches */
    for (int i = 0; i < g_surf_face_count; i++) {
        const SurfFace *f = &g_surf_faces[i];
        if (p->pos.x < f->min_x - PLAYER_RADIUS || p->pos.x > f->max_x + PLAYER_RADIUS) continue;
        if (p->pos.y < f->min_y - PLAYER_RADIUS || p->pos.y > f->max_y + PLAYER_RADIUS) continue;
        if (p->pos.z < f->min_z - PLAYER_RADIUS || p->pos.z > f->max_z + PLAYER_RADIUS) continue;

        float d = point_dist_face(p->pos, f);
        if (d < PLAYER_RADIUS && d > -1.8f && point_near_surf_face(p->pos, f)) {
            p->pos = v3_add(p->pos, v3_scale(f->normal, PLAYER_RADIUS - d));
            if (f->normal.y < HL_SURF_MAX_NY) {
                p->on_ramp = 1;
                p->grounded = 0;
                target_bank = -f->side_sign * 0.28f;
            } else {
                p->grounded = 1;
            }
            if (num_planes < MAX_BUMP_PLANES) {
                planes[num_planes++] = f->normal;
            }
        }
    }

    /* Resolver velocidad contra todos los planos tocados (incluye aristas de 2 planos!) */
    if (num_planes == 1) {
        if (v3_dot(p->vel, planes[0]) < 0.0f) {
            float ob = (planes[0].y < HL_SURF_MAX_NY) ? HL_OVERCLIP : 1.0f;
            p->vel = pm_clip_velocity(p->vel, planes[0], ob);
        }
    } else if (num_planes >= 2) {
        Vec3 orig = p->vel;
        int ok = 0;
        for (int i = 0; i < num_planes; i++) {
            float ob = (planes[i].y < HL_SURF_MAX_NY) ? HL_OVERCLIP : 1.0f;
            p->vel = pm_clip_velocity(orig, planes[i], ob);
            int all_ok = 1;
            for (int j = 0; j < num_planes; j++) {
                if (j != i && v3_dot(p->vel, planes[j]) < 0.0f) { all_ok = 0; break; }
            }
            if (all_ok) { ok = 1; break; }
        }
        if (!ok) {
            /* Deslizar suavemente por la arista (cross product GoldSrc) */
            Vec3 dir = v3_norm(v3_cross(planes[0], planes[1]));
            float proj = v3_dot(dir, orig);
            p->vel = v3_scale(dir, proj);
        }
    }

    /* PM_FinishGravity (segunda mitad de gravedad despues de moverse!) */
    p->vel.y -= HL_GRAVITY * 0.5f * dt;

    p->bank += (target_bank - p->bank) * 8.0f * dt;

    /* Meta o caida al vacio -> Respawn inmediato */
    int hit_goal = (p->pos.z >= 618.0f && p->pos.z <= 654.0f &&
                    fabsf(p->pos.x) <= 18.0f && p->pos.y <= -148.0f && p->pos.y >= -160.0f);
    if (hit_goal || p->pos.y < -195.0f || p->pos.z > 670.0f) {
        reset_player(p);
    }
}

static void update_player(Player *p, const PadInput *in, float dt, float time_s) {
    (void)time_s;
    if (p->respawn_flash > 0.0f) {
        p->respawn_flash -= dt * 2.2f;
        if (p->respawn_flash < 0.0f) p->respawn_flash = 0.0f;
    }

    /* Animaciones suaves del Karambit */
    if ((in->pressed & (PAD_R1 | PAD_SQUARE)) && p->slash_t <= 0.01f) p->slash_t = 1.0f;
    if ((in->pressed & (PAD_TRIANGLE | PAD_L1)) && p->inspect_t <= 0.01f) p->inspect_t = 1.0f;
    if (p->slash_t > 0.0f) { p->slash_t -= dt * 3.1f; if (p->slash_t < 0.0f) p->slash_t = 0.0f; }
    if (p->inspect_t > 0.0f) { p->inspect_t -= dt * 0.72f; if (p->inspect_t < 0.0f) p->inspect_t = 0.0f; }

    if (in->pressed & PAD_SELECT) {
        reset_player(p);
        return;
    }

    /* Camara sedosa con suavizado de entrada DualShock 2 */
    p->yaw_target   += in->rx * 2.55f * dt;
    p->pitch_target  = clampf(p->pitch_target - in->ry * 1.85f * dt, -1.25f, 1.25f);
    if (in->held & PAD_LEFT)  p->yaw_target -= 2.2f * dt;
    if (in->held & PAD_RIGHT) p->yaw_target += 2.2f * dt;

    float prev_yaw = p->yaw;
    float cam_k = clampf(16.0f * dt, 0.0f, 1.0f);
    p->yaw   += (p->yaw_target - p->yaw) * cam_k;
    p->pitch += (p->pitch_target - p->pitch) * cam_k;
    float yaw_rate = (p->yaw - prev_yaw) / (dt > 0.0001f ? dt : 0.016f);
    p->yaw_lag += (yaw_rate - p-
