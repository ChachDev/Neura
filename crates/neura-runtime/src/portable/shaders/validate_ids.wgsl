struct Bounds { count:u32, classes:u32, ignore_low:u32, ignore_high:u32, allow_ignore:u32, groups_x:u32, pad0:u32, pad1:u32 }
@group(0) @binding(0) var<storage,read> ids:array<u32>;
@group(0) @binding(1) var<storage,read_write> invalid:atomic<u32>;
@group(0) @binding(2) var<uniform> bounds:Bounds;
@compute @workgroup_size(64,1,1)
fn validate_ids(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x+gid.y*bounds.groups_x*64u;if(i>=bounds.count){return;}
  let low=ids[2u*i];let high=ids[2u*i+1u];
  let ignored=bounds.allow_ignore!=0u && low==bounds.ignore_low && high==bounds.ignore_high;
  if(!ignored && (high!=0u || low>=bounds.classes)){atomicStore(&invalid,1u);}
}
