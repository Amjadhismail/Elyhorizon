struct Draw {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
}

@group(0) @binding(0) var<storage, read> source: array<Draw>;
@group(0) @binding(1) var<storage, read_write> compacted: array<Draw>;
@group(0) @binding(2) var<storage, read_write> draw_count: u32;
@group(0) @binding(3) var<uniform> params: vec4<u32>;

var<workgroup> prefix: array<u32, 64>;

// A single arena page keeps one vertex buffer bound. Scatter surviving
// commands in source order, so overlapping geometry keeps its draw order.
@compute @workgroup_size(64)
fn compact(@builtin(local_invocation_index) lane: u32) {
    var offset = 0u;
    for (var base = 0u; base < params.x; base += 64u) {
        let i = base + lane;
        var live = 0u;
        if i < params.x {
            live = select(0u, 1u, source[i].instance_count != 0u);
        }
        prefix[lane] = live;
        workgroupBarrier();
        for (var stride = 1u; stride < 64u; stride *= 2u) {
            var earlier = 0u;
            if lane >= stride {
                earlier = prefix[lane - stride];
            }
            workgroupBarrier();
            prefix[lane] += earlier;
            workgroupBarrier();
        }
        if live != 0u {
            compacted[offset + prefix[lane] - 1u] = source[i];
        }
        offset += prefix[63];
        workgroupBarrier();
    }
    if lane == 0u {
        draw_count = offset;
    }
}
