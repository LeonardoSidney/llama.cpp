#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// The state of the MoE expert cache, see ggml-cuda/internal-ops.cu for the layout.
// The ops are serial on the lists and run in one workgroup.

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform parameter
{
    uint il;
    uint n_ids;
    uint n_tokens;
    uint n_expert;
    uint n_layer;
    uint n_slots;
    uint n_class;
    uint n_decay;
    uint ids_offset;
};

layout(binding = 0, std430) readonly buffer IDS { int data_ids[]; };
layout(binding = 1, std430) coherent buffer D { int data_d[]; };
layout(binding = 2, std430) coherent buffer MAP { int data_map[]; };
layout(binding = 3, std430) coherent buffer LRU { int data_lru[]; };
layout(binding = 4, std430) coherent buffer CRF { float data_crf[]; };
layout(binding = 5, std430) coherent buffer LAST { int64_t data_last[]; };
layout(binding = 6, std430) coherent buffer CLOCK { int64_t data_clock[]; };
layout(binding = 7, std430) readonly buffer DECAY { float data_decay[]; };

#define KEY_OF(s)  data_lru[(s)]
#define PREV(s)    data_lru[n_slots + (s)]
#define NEXT(s)    data_lru[2u*n_slots + (s)]
#define LIST_OF(s) data_lru[3u*n_slots + (s)]
#define HEAD(c)    data_lru[4u*n_slots + (c)]
#define TAIL(c)    data_lru[4u*n_slots + n_class + (c)]
#define N_FILLED   data_lru[4u*n_slots + 2u*n_class]
#define LOG(i)     data_lru[4u*n_slots + 2u*n_class + 1u + (i)]

void sync_all() {
    memoryBarrierBuffer();
    memoryBarrierShared();
    barrier();
}

// move slot s to the most recently used end of list c
void cache_move(const int s, const int c) {
    const int from = LIST_OF(s);
    if (from == c && s == TAIL(from)) {
        return;
    }
    if (PREV(s) >= 0) {
        NEXT(PREV(s)) = NEXT(s);
    } else {
        HEAD(from) = NEXT(s);
    }
    if (NEXT(s) >= 0) {
        PREV(NEXT(s)) = PREV(s);
    } else {
        TAIL(from) = PREV(s);
    }
    PREV(s) = TAIL(c);
    NEXT(s) = -1;
    if (TAIL(c) >= 0) {
        NEXT(TAIL(c)) = s;
    } else {
        HEAD(c) = s;
    }
    TAIL(c)    = s;
    LIST_OF(s) = c;
}

// fma rounds the same as on the host
void cache_use(const uint key) {
    const int64_t d = data_clock[il] - data_last[key];
    const float f = d >= 0 && d < int64_t(n_decay) ? data_decay[uint(d)] : 0.0;
    precise float crf = fma(data_crf[key], f, 1.0);
    data_crf[key]  = crf;
    data_last[key] = data_clock[il];
}

int cache_class_of(const uint key) {
    const float crf = data_crf[key];
    int c = 0;
    for (uint i = 1; i < n_class; ++i) {
        c += crf >= data_decay[n_decay + i] ? 1 : 0;
    }
    return c;
}
