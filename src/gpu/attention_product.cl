// A workgroup computes 32 queries by 32 columns for one head. For Q K^T
// columns are keys, and for P V they are features. Scores use [row,head,key]
// so the same 64-lane softmax as the row kernel can normalize each row.
__kernel void attention_product(__global const float *a, __global const float *b,
                                __global float *out, int keys, int heads, int width,
                                int first, float scale, int values) {
    int x = get_local_id(0), y = get_local_id(1), head = get_group_id(2);
    int row = get_group_id(1)*32, column = get_group_id(0)*32;
    int depth = values ? keys : width, columns = values ? width : keys;
    int input_row = row + (values ? 0 : first);
    int output_row = row + (values ? first : 0);
    __local float left[32][9], right[8][33];
    float sums[4][4] = {0};
    for (int base = 0; base < depth; base += 8) {
        for (int i = 0; i < 32; i += 8) {
            int r = y + i;
            left[r][x] = base+x < depth ? a[((input_row+r)*heads+head)*depth+base+x] : 0.f;
            if (values) {
                int d = column+i+x;
                right[y][i+x] = base+y < keys && d < width ? b[((base+y)*heads+head)*width+d] : 0.f;
            } else {
                right[x][r] = column+r < keys ? b[((column+r)*heads+head)*width+base+x] : 0.f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = left[y+8*r][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    sums[r][c] = fma(v, right[k][x+8*c], sums[r][c]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int r = 0; r < 4; ++r) {
        int start = ((output_row+y+8*r)*heads+head)*columns;
        for (int c = 0; c < 4; ++c) {
            int j = column+x+8*c;
            if (j < columns) out[start+j] = values ? sums[r][c] : sums[r][c]*scale;
        }
    }
}

__kernel void attention_softmax(__global float *data, int keys, __local float *scores) {
    int lane = get_local_id(0), start = get_group_id(0)*keys;
    __local float partial[64];
    float maximum = -INFINITY;
    for (int key = lane; key < keys; key += 64) {
        scores[key] = data[start+key];
        maximum = fmax(maximum, scores[key]);
    }
    normalize_attention(scores, partial, maximum, keys, lane);
    for (int key = lane; key < keys; key += 64) data[start+key] = scores[key];
}
