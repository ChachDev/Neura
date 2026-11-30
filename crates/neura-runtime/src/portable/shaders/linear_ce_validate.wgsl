// Parallel finite checks with a constant four-byte status, independent of |W|.
// Matches the resident common bind layout. Input mode scans H/W/B and optional G;
// output mode scans operand zero only. No tensor payload is downloaded.
struct Parameters { words:array<vec4<u32>,48> }
@group(0) @binding(0) var<storage,read> hidden:array<u32>;
@group(0) @binding(1) var<storage,read> weight:array<u32>;
@group(0) @binding(2) var<storage,read> bias:array<u32>;
@group(0) @binding(4) var<storage,read> gradient:array<u32>;
@group(0) @binding(6) var<storage,read_write> status:atomic<u32>;
@group(0) @binding(7) var<uniform> parameters:Parameters;
fn p(i:u32)->u32{return parameters.words[i/4u][i%4u];}
fn count(slot:u32)->u32{return p(33u+slot*20u);}
fn bad(bits:u32)->bool{return (bits&0x7f800000u)==0x7f800000u;}
@compute @workgroup_size(64,1,1)
fn linear_ce_validate(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=gid.x+gid.y*p(2u)*64u;if(i>=p(1u)){return;}
  var flags=0u;
  if(i<count(0u) && bad(hidden[i])){flags|=1u;}
  if(p(4u)==0u){
    if(i<count(1u) && bad(weight[i])){flags|=2u;}
    if(i<count(2u) && bad(bias[i])){flags|=4u;}
    if(p(5u)!=0u && i==0u && bad(gradient[0])){flags|=8u;}
  }
  if(flags!=0u){atomicOr(&status,flags);}
}
