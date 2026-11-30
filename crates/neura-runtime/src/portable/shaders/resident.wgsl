// Resident f32 kernels. Tensor payloads never cross the host between operations.
struct Parameters { words: array<vec4<u32>, 48> }
@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<storage, read> b: array<u32>;
@group(0) @binding(2) var<storage, read> c: array<u32>;
@group(0) @binding(3) var<storage, read> d: array<u32>;
@group(0) @binding(4) var<storage, read> e: array<u32>;
@group(0) @binding(5) var<storage, read> f: array<u32>;
@group(0) @binding(6) var<storage, read_write> result: array<u32>;
@group(0) @binding(7) var<uniform> parameters: Parameters;
fn p(i:u32)->u32 { return parameters.words[i/4u][i%4u]; }
fn fp(i:u32)->f32 { return bitcast<f32>(p(i)); }
fn base(s:u32)->u32 { return 32u+s*20u; }
fn rank(s:u32)->u32 { return p(base(s)); }
fn count(s:u32)->u32 { return p(base(s)+1u); }
fn shape(s:u32,k:u32)->u32 { return p(base(s)+2u+k); }
fn stride(s:u32,k:u32)->u32 { return p(base(s)+10u+k); }
fn dim(s:u32,k:u32)->u32 { return shape(s,8u-rank(s)+k); }
fn raw(s:u32,i:u32)->u32 {
  switch s { case 0u: {return a[i];} case 1u:{return b[i];} case 2u:{return c[i];}
    case 3u:{return d[i];} case 4u:{return e[i];} default:{return f[i];} }
}
fn value(s:u32,i:u32)->f32 { return bitcast<f32>(raw(s,i)); }
fn put(i:u32,x:f32) { result[i]=bitcast<u32>(x); }
fn copy_value(i:u32,s:u32,j:u32) {
  if(p(base(6u)+18u)==1u) {result[2u*i]=raw(s,2u*j);result[2u*i+1u]=raw(s,2u*j+1u);}
  else {result[i]=raw(s,j);}
}
fn output_index(i:u32,s:u32)->u32 {
  var j=0u;
  for(var k=0u;k<8u;k++) {
    if(shape(s,k)!=1u) {j+=((i/stride(6u,k))%shape(6u,k))*stride(s,k);}
  }
  return j;
}
fn global_index(gid:vec3<u32>)->u32 {return gid.x+gid.y*p(2u)*64u;}
fn group_index(wid:vec3<u32>)->u32 {return wid.x+wid.y*p(2u);}
fn rounded_bf16(x:f32)->f32 {
  let bits=bitcast<u32>(x);
  if((bits&0x7f800000u)==0x7f800000u) {return x;}
  return bitcast<f32>((bits+0x7fffu+((bits>>16u)&1u))&0xffff0000u);
}
fn sigmoid(x:f32)->f32 {
  if(x>=0.0) {return 1.0/(1.0+exp(-x));}
  let ex=exp(x);return ex/(1.0+ex);
}
fn unary(op:u32,x:f32)->f32 {
  switch op {
    case 0u:{return -x;} case 1u:{return exp(x);} case 2u:{return log(x);}
    case 3u:{return sqrt(x);} case 4u:{return inverseSqrt(x);} case 5u:{return tanh(x);}
    case 6u:{return max(x,0.0);} case 7u:{return x*sigmoid(x);}
    case 8u:{return abs(x);} default:{return rounded_bf16(x);}
  }
}
fn unary_grad(op:u32,x:f32,y:f32,g:f32)->f32 {
  switch op {
    case 0u:{return -g;} case 1u:{return g*y;} case 2u:{return g/x;}
    case 3u:{return g/(2.0*y);} case 4u:{return -0.5*g*y*y*y;}
    case 5u:{return g*(1.0-y*y);} case 6u:{return select(0.0,g,x>0.0);}
    case 7u:{let s=sigmoid(x);return g*(s+x*s*(1.0-s));}
    case 8u:{return select(select(0.0,g,x>0.0),-g,x<0.0);}
    default:{return g;}
  }
}
@compute @workgroup_size(64,1,1)
fn elementwise(@builtin(global_invocation_id) gid:vec3<u32>) {
  let i=global_index(gid);if(i>=p(1u)){return;}
  switch p(0u) {
    case 0u:{put(i,fp(4u));}
    case 1u:{
      let x=value(0u,output_index(i,0u));let y=value(1u,output_index(i,1u));
      switch p(4u) {case 0u:{put(i,x+y);}case 1u:{put(i,x-y);}case 2u:{put(i,x*y);}default:{put(i,x/y);}}
    }
    case 2u:{put(i,unary(p(4u),value(0u,i)));}
    case 3u:{put(i,unary_grad(p(4u),value(0u,i),value(1u,i),value(2u,i)));}
    case 4u:{copy_value(i,0u,output_index(i,0u));}
    case 5u:{
      var origin=0u;var combinations=1u;
      for(var axis=0u;axis<8u;axis++){
        if(shape(6u,axis)==1u && shape(0u,axis)!=1u){combinations*=shape(0u,axis);}
        else {origin+=((i/stride(6u,axis))%shape(6u,axis))*stride(0u,axis);}
      }
      var total=0.0;
      for(var j=0u;j<combinations;j++){
        var remainder=j;var index=origin;
        for(var axis=8u;axis>0u;axis--){
          let k=axis-1u;
          if(shape(6u,k)==1u && shape(0u,k)!=1u){index+=(remainder%shape(0u,k))*stride(0u,k);remainder/=shape(0u,k);}
        }
        total+=value(0u,index);
      }
      put(i,total);
    }
    case 6u:{
      var index=0u;let axis1=p(4u);let axis2=p(5u);
      for(var k=0u;k<8u;k++){
        var source=k;if(k==axis1){source=axis2;}else if(k==axis2){source=axis1;}
        index+=((i/stride(6u,k))%shape(6u,k))*stride(0u,source);
      }
      copy_value(i,0u,index);
    }
    case 7u:{
      var index=p(5u)*stride(0u,p(4u));
      for(var k=0u;k<8u;k++){index+=((i/stride(6u,k))%shape(6u,k))*stride(0u,k);}
      copy_value(i,0u,index);
    }
    case 8u:{
      let axis=p(4u);let coordinate=(i/stride(6u,axis))%shape(6u,axis);
      if(coordinate<p(5u) || coordinate>=p(5u)+shape(0u,axis)){put(i,0.0);return;}
      var index=0u;
      for(var k=0u;k<8u;k++){
        var x=(i/stride(6u,k))%shape(6u,k);if(k==axis){x-=p(5u);}index+=x*stride(0u,k);
      }
      put(i,value(0u,index));
    }
    case 9u:{
      let reduction=p(5u);let inner=p(6u);let origin=(i/inner)*reduction*inner+i%inner;
      var total=0.0;var finite=1u;
      for(var j=0u;j<reduction;j++){
        let index=origin+j*inner;let x=value(0u,index);
        if(p(4u)==2u){if((raw(0u,index)&0x7fffffffu)>0x7f800000u){finite=0u;}total=max(total,abs(x));}
        else if(p(4u)==3u){if((raw(0u,index)&0x7f800000u)==0x7f800000u){finite=0u;}}
        else {total+=x;}
      }
      if(p(4u)==2u && finite==0u){total=bitcast<f32>(0x7fc00000u);}
      if(p(4u)==1u){total/=f32(reduction);}
      if(p(4u)==3u){total=f32(finite);}
      put(i,total);
    }
    case 10u:{
      let width=dim(0u,1u);let id=b[2u*(i/width)];put(i,value(0u,id*width+i%width));
    }
    case 11u:{
      let width=p(4u);let channel=i%width;let position=(i/width)%p(5u)+p(6u);
      var angle=f32(position)*pow(fp(7u),-f32((channel/2u)*2u)/f32(width));
      if(p(8u)!=0u){angle=-angle;}
      let other=i-channel+(channel^1u);let x=value(0u,i);let y=value(0u,other);
      if((channel&1u)==0u){put(i,x*cos(angle)-y*sin(angle));}
      else {put(i,x*cos(angle)+y*sin(angle));}
    }
    case 13u:{
      let classes=p(4u);let row=i/classes;let ignored=b[2u*row]==p(5u) && b[2u*row+1u]==p(6u);
      let valid=e[0];if(ignored || valid==0u){put(i,0.0);return;}
      let probability=exp((value(0u,i)-value(3u,3u*row))-value(3u,3u*row+1u));
      let indicator=select(0.0,1.0,i%classes==b[2u*row]);
      put(i,(probability-indicator)*value(2u,0u)/f32(valid));
    }
    default:{put(i,0.0);}
  }
}
var<workgroup> reduce_a:array<f32,64>;
var<workgroup> reduce_b:array<f32,64>;
var<workgroup> reduce_n:array<u32,64>;
var<workgroup> shared_mean:f32;
var<workgroup> shared_inverse:f32;
var<workgroup> shared_m:f32;
var<workgroup> shared_sum:f32;
var<workgroup> shared_alpha:f32;
var<workgroup> shared_beta:f32;
var<workgroup> shared_delta:f32;
fn sum_pair(lane:u32){
  workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){reduce_a[lane]+=reduce_a[lane+step];reduce_b[lane]+=reduce_b[lane+step];}
    workgroupBarrier();
  }
}
fn maximum(lane:u32){
  workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){reduce_a[lane]=max(reduce_a[lane],reduce_a[lane+step]);}
    workgroupBarrier();
  }
}
@compute @workgroup_size(64,1,1)
fn norm(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);let width=p(4u);if(row>=p(1u)/width){return;}
  let lane=lid.x;let start=row*width;var largest=0.0;
  for(var j=lane;j<width;j+=64u){largest=max(largest,abs(value(0u,start+j)));}
  reduce_a[lane]=largest;maximum(lane);
  if(lane==0u){shared_m=max(reduce_a[0],sqrt(fp(6u)));}
  workgroupBarrier();var sum=0.0;
  for(var j=lane;j<width;j+=64u){sum+=((value(0u,start+j)/shared_m)-(value(0u,start)/shared_m))/f32(width);}
  reduce_a[lane]=sum;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){shared_mean=select(value(0u,start)/shared_m+reduce_a[0],0.0,p(5u)!=0u);}
  workgroupBarrier();var square=0.0;
  for(var j=lane;j<width;j+=64u){let z=value(0u,start+j)/shared_m-shared_mean;square+=(z*z)/f32(width);}
  reduce_a[lane]=square;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){
    shared_sum=sqrt(reduce_a[0]+(fp(6u)/shared_m)/shared_m);shared_inverse=(1.0/shared_m)/shared_sum;
    if(p(5u)==0u && reduce_a[0]==0.0){shared_sum=1.0;shared_inverse=inverseSqrt(fp(6u));}
  }
  workgroupBarrier();
  if(p(7u)==0u){
    for(var j=lane;j<width;j+=64u){put(start+j,(value(0u,start+j)/shared_m-shared_mean)/shared_sum);}
  } else {
    var sg=0.0;var sgx=0.0;
    for(var j=lane;j<width;j+=64u){
      let g=value(1u,start+j);let y=(value(0u,start+j)/shared_m-shared_mean)/shared_sum;
      sg+=g/f32(width);sgx+=(g/f32(width))*y;
    }
    reduce_a[lane]=sg;reduce_b[lane]=sgx;sum_pair(lane);
    for(var j=lane;j<width;j+=64u){
      let y=(value(0u,start+j)/shared_m-shared_mean)/shared_sum;
      let mean_g=select(reduce_a[0],0.0,p(5u)!=0u);
      put(start+j,shared_inverse*(value(1u,start+j)-mean_g-y*reduce_b[0]));
    }
  }
}
var<workgroup> tile_a:array<f32,256>;
var<workgroup> tile_b:array<f32,256>;
fn batch_index(flat:u32,slot:u32)->u32 {
  var remainder=flat;var result_index=0u;var running=1u;
  for(var j=6u;j>0u;j--){
    let axis=j-1u;let coordinate=remainder%shape(6u,axis);remainder/=shape(6u,axis);
    if(shape(slot,axis)!=1u){result_index+=coordinate*running;}running*=shape(slot,axis);
  }
  return result_index;
}
@compute @workgroup_size(16,16,1)
fn matmul(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);let m=p(4u);let k=p(5u);let n=p(6u);
  let tiles_m=(m+15u)/16u;let tiles_n=(n+15u)/16u;let batch=group/(tiles_m*tiles_n);
  if(batch>=p(7u)){return;}
  let matrix_tile=group%(tiles_m*tiles_n);
  let row=(matrix_tile/tiles_n)*16u+lid.y;let column=(matrix_tile%tiles_n)*16u+lid.x;
  let batch_a=batch_index(batch,0u);let batch_b=batch_index(batch,1u);let local=lid.y*16u+lid.x;
  var total=0.0;
  for(var block=0u;block<(k+15u)/16u;block++){
    let ak=block*16u+lid.x;let bk=block*16u+lid.y;
    tile_a[local]=0.0;tile_b[local]=0.0;
    if(row<m && ak<k){tile_a[local]=value(0u,(batch_a*m+row)*k+ak);}
    if(bk<k && column<n){tile_b[local]=value(1u,(batch_b*k+bk)*n+column);}
    workgroupBarrier();
    for(var j=0u;j<16u;j++){total+=tile_a[lid.y*16u+j]*tile_b[j*16u+lid.x];}
    workgroupBarrier();
  }
  if(row<m && column<n){put((batch*m+row)*n+column,total);}
}
@compute @workgroup_size(64,1,1)
fn log_softmax(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);let width=p(4u);let inner=p(5u);if(row>=p(1u)/width){return;}
  let lane=lid.x;let start=(row/inner)*width*inner+row%inner;var largest=bitcast<f32>(0xff7fffffu);
  for(var j=lane;j<width;j+=64u){largest=max(largest,value(0u,start+j*inner));}
  reduce_a[lane]=largest;maximum(lane);
  if(lane==0u){shared_m=reduce_a[0];}workgroupBarrier();let max_value=shared_m;var total=0.0;
  for(var j=lane;j<width;j+=64u){total+=exp(value(0u,start+j*inner)-max_value);}
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);let normalization=log(reduce_a[0]);
  for(var j=lane;j<width;j+=64u){put(start+j*inner,(value(0u,start+j*inner)-max_value)-normalization);}
}
@compute @workgroup_size(64,1,1)
fn ce_rows(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);let width=p(4u);if(row>=p(7u)){return;}
  let lane=lid.x;let start=row*width;
  let ignored=b[2u*row]==p(5u) && b[2u*row+1u]==p(6u);
  var largest=bitcast<f32>(0xff7fffffu);for(var j=lane;j<width;j+=64u){largest=max(largest,value(0u,start+j));}
  reduce_a[lane]=largest;maximum(lane);
  if(lane==0u){shared_m=reduce_a[0];}workgroupBarrier();let max_value=shared_m;var total=0.0;
  for(var j=lane;j<width;j+=64u){total+=exp(value(0u,start+j)-max_value);}
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){
    if(ignored){result[3u*row]=0u;result[3u*row+1u]=0u;result[3u*row+2u]=0u;return;}
    if(p(8u)==0u){put(3u*row,(max_value-value(0u,start+b[2u*row]))+log(reduce_a[0]));}
    else {put(3u*row,max_value);put(3u*row+1u,log(reduce_a[0]));}
    result[3u*row+2u]=1u;
  }
}
@compute @workgroup_size(64,1,1)
fn ce_reduce(@builtin(local_invocation_id) lid:vec3<u32>){
  let lane=lid.x;var valid=0u;
  for(var row=lane;row<p(4u);row+=64u){valid+=a[3u*row+2u];}
  reduce_n[lane]=valid;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){reduce_n[lane]+=reduce_n[lane+step];}workgroupBarrier();
  }
  if(p(5u)==1u){if(lane==0u){result[0]=reduce_n[0];}return;}
  var total=0.0;
  if(reduce_n[0]!=0u){
    for(var row=lane;row<p(4u);row+=64u){total+=value(0u,3u*row)/f32(reduce_n[0]);}
  }
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){put(0u,reduce_a[0]);}
}
@compute @workgroup_size(64,1,1)
fn count_valid(@builtin(local_invocation_id) lid:vec3<u32>){
  let lane=lid.x;var valid=0u;
  for(var i=lane;i<count(0u);i+=64u){if(a[2u*i]!=p(4u) || a[2u*i+1u]!=p(5u)){valid++;}}
  reduce_n[lane]=valid;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){if(lane<step){reduce_n[lane]+=reduce_n[lane+step];}workgroupBarrier();}
  if(lane==0u){result[0]=reduce_n[0];result[1]=0u;}
}

fn attention_kv_group(query_group:u32)->u32 {
  return (query_group/p(11u))*p(12u)+(query_group%p(11u))/(p(11u)/p(12u));
}

// Row-streamed attention: O(B*H*Q*D) resident output/auxiliary storage,
// never a [Q,K] score tensor. Workgroups own disjoint output rows.
// Online output is a normalized weighted mean to avoid overflowing a sum
// of large V values when their final average is representable.
@compute @workgroup_size(64,1,1)
fn attention(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);let queries=p(4u);let keys=p(5u);let width=p(6u);let values=p(7u);
  if(row>=p(9u)*queries){return;}
  let lane=lid.x;let batch=attention_kv_group(row/queries);let query=row%queries;let scale=inverseSqrt(f32(width));
  for(var j=lane;j<values;j+=64u){put(row*values+j,0.0);}
  if(lane==0u){shared_m=bitcast<f32>(0xff7fffffu);shared_sum=0.0;}
  workgroupBarrier();
  var key_count=keys;if(p(8u)!=0u){key_count=min(keys,query+1u);}
  for(var key=0u;key<key_count;key++){
    var score=0.0;for(var j=lane;j<width;j+=64u){score+=value(0u,row*width+j)*value(1u,(batch*keys+key)*width+j);}
    reduce_a[lane]=score;reduce_b[lane]=0.0;sum_pair(lane);
    if(lane==0u){
      let next_m=max(shared_m,reduce_a[0]*scale);
      let previous_weight=shared_sum*exp(shared_m-next_m);let current_weight=exp(reduce_a[0]*scale-next_m);
      shared_sum=previous_weight+current_weight;shared_alpha=previous_weight/shared_sum;shared_beta=current_weight/shared_sum;shared_m=next_m;
    }
    workgroupBarrier();
    for(var j=lane;j<values;j+=64u){put(row*values+j,bitcast<f32>(result[row*values+j])*shared_alpha+value(2u,(batch*keys+key)*values+j)*shared_beta);}
    workgroupBarrier();
  }
}
// Backward stores max and logsum separately, plus the softmax-weighted
// dot(G,V) mean once per query. Separating max/logsum preserves small
// normalizers even when the score magnitude is very large.
// This reuses no retained quadratic attention activation.
@compute @workgroup_size(64,1,1)
fn attention_aux(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);let queries=p(4u);let keys=p(5u);let width=p(6u);let values=p(7u);
  if(row>=p(9u)*queries){return;}
  let lane=lid.x;let batch=attention_kv_group(row/queries);let query=row%queries;let scale=inverseSqrt(f32(width));
  if(lane==0u){shared_m=bitcast<f32>(0xff7fffffu);shared_sum=0.0;shared_delta=0.0;}
  workgroupBarrier();var key_count=keys;if(p(8u)!=0u){key_count=min(keys,query+1u);}
  for(var key=0u;key<key_count;key++){
    var score=0.0;var dp=0.0;
    for(var j=lane;j<width;j+=64u){score+=value(0u,row*width+j)*value(1u,(batch*keys+key)*width+j);}
    for(var j=lane;j<values;j+=64u){dp+=value(3u,row*values+j)*value(2u,(batch*keys+key)*values+j);}
    reduce_a[lane]=score;reduce_b[lane]=dp;sum_pair(lane);
    if(lane==0u){
      let next_m=max(shared_m,reduce_a[0]*scale);let alpha=exp(shared_m-next_m);let beta=exp(reduce_a[0]*scale-next_m);
      let previous_weight=shared_sum*alpha;shared_sum=previous_weight+beta;
      shared_delta=shared_delta*(previous_weight/shared_sum)+reduce_b[0]*(beta/shared_sum);shared_m=next_m;
    }
    workgroupBarrier();
  }
  if(lane==0u){put(3u*row,shared_m);put(3u*row+1u,log(shared_sum));put(3u*row+2u,shared_delta);}
}
@compute @workgroup_size(64,1,1)
fn attention_backward(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);let queries=p(4u);let keys=p(5u);let width=p(6u);let values=p(7u);let gradient_input=p(10u);
  let head_group=p(11u)/p(12u);
  let rows=select(keys,queries,gradient_input==0u);
  let head_batches=select((p(9u)/p(11u))*p(12u),p(9u),gradient_input==0u);
  if(group>=head_batches*rows){return;}
  let lane=lid.x;let batch=group/rows;let position=group%rows;let out_width=select(width,values,gradient_input==2u);
  let scale=inverseSqrt(f32(width));
  for(var j=lane;j<out_width;j+=64u){put(group*out_width+j,0.0);}
  workgroupBarrier();
  var iterations=queries*head_group;
  if(gradient_input==0u){iterations=keys;if(p(8u)!=0u){iterations=min(keys,position+1u);}}
  for(var step=0u;step<iterations;step++){
    var query=0u;var key=position;var query_batch=0u;var key_batch=batch;
    if(gradient_input==0u){
      query=position;key=step;query_batch=batch;key_batch=attention_kv_group(batch);
    } else {
      query=step%queries;
      query_batch=(batch/p(12u))*p(11u)+(batch%p(12u))*head_group+step/queries;
    }
    if(p(8u)!=0u && key>query){continue;}
    let query_row=query_batch*queries+query;let key_row=key_batch*keys+key;
    var score=0.0;var dp=0.0;
    for(var j=lane;j<width;j+=64u){score+=value(0u,query_row*width+j)*value(1u,key_row*width+j);}
    if(gradient_input!=2u){for(var j=lane;j<values;j+=64u){dp+=value(3u,query_row*values+j)*value(2u,key_row*values+j);}}
    reduce_a[lane]=score;reduce_b[lane]=dp;sum_pair(lane);
    if(lane==0u){
      let probability=exp((reduce_a[0]*scale-value(4u,3u*query_row))-value(4u,3u*query_row+1u));
      shared_beta=probability;
      if(gradient_input!=2u){shared_beta*=scale*(reduce_b[0]-value(4u,3u*query_row+2u));}
    }
    workgroupBarrier();
    for(var j=lane;j<out_width;j+=64u){
      var operand=0.0;
      if(gradient_input==0u){operand=value(1u,key_row*width+j);}
      else if(gradient_input==1u){operand=value(0u,query_row*width+j);}
      else{operand=value(3u,query_row*values+j);}
      put(group*out_width+j,bitcast<f32>(result[group*out_width+j])+shared_beta*operand);
    }
    workgroupBarrier();
  }
}
// Stable ordering of repeated embedding IDs: integer bitonic sorting by
// (token ID, original position), then independent segmented summation.
// The gradient uses no floating-point atomics and no host token download.
@compute @workgroup_size(64,1,1)
fn embedding_sort_init(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=global_index(gid);if(i>=p(1u)){return;}
  if(i<count(0u)){result[2u*i]=a[2u*i];result[2u*i+1u]=i;}
  else {result[2u*i]=0xffffffffu;result[2u*i+1u]=0xffffffffu;}
}
@compute @workgroup_size(64,1,1)
fn embedding_sort_step(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=global_index(gid);if(i>=p(1u)){return;}
  let other=i^p(4u);if(other<=i || other>=p(1u)){return;}
  let key_i=result[2u*i];let index_i=result[2u*i+1u];
  let key_j=result[2u*other];let index_j=result[2u*other+1u];
  let greater=key_i>key_j || (key_i==key_j && index_i>index_j);
  let less=key_i<key_j || (key_i==key_j && index_i<index_j);
  let ascending=(i&p(5u))==0u;
  if((ascending && greater) || (!ascending && less)){
    result[2u*i]=key_j;result[2u*i+1u]=index_j;result[2u*other]=key_i;result[2u*other+1u]=index_i;
  }
}
@compute @workgroup_size(64,1,1)
fn embedding_ranges(@builtin(global_invocation_id) gid:vec3<u32>){
  let id=global_index(gid);if(id>=p(1u)){return;}
  var lo=0u;var hi=p(4u);
  loop {if(lo>=hi){break;}let mid=lo+(hi-lo)/2u;if(a[2u*mid]<id){lo=mid+1u;}else{hi=mid;}}
  result[2u*id]=lo;hi=p(4u);
  loop {if(lo>=hi){break;}let mid=lo+(hi-lo)/2u;if(a[2u*mid]<=id){lo=mid+1u;}else{hi=mid;}}
  result[2u*id+1u]=lo;
}
@compute @workgroup_size(64,1,1)
fn embedding_backward(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=global_index(gid);if(i>=p(1u)){return;}
  let width=p(4u);let row=i/width;let column=i%width;var total=0.0;
  for(var j=c[2u*row];j<c[2u*row+1u];j++){total+=value(0u,b[2u*j+1u]*width+column);}
  put(i,total);
}

// Parallel axis reductions avoid one thread scanning an entire model tensor.
@compute @workgroup_size(64,1,1)
fn reduce_axis(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);if(row>=p(1u)){return;}
  let lane=lid.x;let reduction=p(5u);let inner=p(6u);let origin=(row/inner)*reduction*inner+row%inner;
  var total=0.0;var flag=1u;
  for(var j=lane;j<reduction;j+=64u){
    let index=origin+j*inner;let x=value(0u,index);let bits=raw(0u,index);
    if(p(4u)==2u){if((bits&0x7fffffffu)>0x7f800000u){flag=0u;}total=max(total,abs(x));}
    else if(p(4u)==3u){if((bits&0x7f800000u)==0x7f800000u){flag=0u;}}
    else if(p(4u)==1u){total+=x/f32(reduction);}
    else{total+=x;}
  }
  reduce_a[lane]=total;reduce_n[lane]=flag;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){
      if(p(4u)==2u){reduce_a[lane]=max(reduce_a[lane],reduce_a[lane+step]);}
      else{reduce_a[lane]+=reduce_a[lane+step];}
      reduce_n[lane]&=reduce_n[lane+step];
    }
    workgroupBarrier();
  }
  if(lane==0u){
    if(p(4u)==3u){put(row,f32(reduce_n[0]));}
    else if(p(4u)==2u && reduce_n[0]==0u){result[row]=0x7fc00000u;}
    else{put(row,reduce_a[0]);}
  }
}

@compute @workgroup_size(64,1,1)
fn reduce_blocks(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);if(group>=p(1u)){return;}
  let lane=lid.x;let first=group*4096u;let end=min(count(0u),first+4096u);
  var total=0.0;var flag=1u;
  for(var i=first+lane;i<end;i+=64u){
    let x=value(0u,i);let bits=raw(0u,i);
    if(p(4u)==2u){if((bits&0x7fffffffu)>0x7f800000u){flag=0u;}total=max(total,abs(x));}
    else if(p(4u)==3u){if((bits&0x7f800000u)==0x7f800000u){flag=0u;}}
    else if(p(4u)==4u){if(x!=1.0){flag=0u;}}
    else if(p(4u)==1u){total+=x/f32(p(5u));}
    else{total+=x;}
  }
  reduce_a[lane]=total;reduce_n[lane]=flag;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){
      if(p(4u)==2u){reduce_a[lane]=max(reduce_a[lane],reduce_a[lane+step]);}
      else{reduce_a[lane]+=reduce_a[lane+step];}
      reduce_n[lane]&=reduce_n[lane+step];
    }workgroupBarrier();
  }
  if(lane==0u){
    if(p(4u)==3u || p(4u)==4u){put(group,f32(reduce_n[0]));}
    else if(p(4u)==2u && reduce_n[0]==0u){result[group]=0x7fc00000u;}
    else{put(group,reduce_a[0]);}
  }
}


// Fused linear cross entropy. Only one [rows, chunk_capacity] projection
// buffer and [rows, 4] online statistics are live, never [rows, vocabulary].
// Header: 4 rows, 5 features, 6 vocabulary, 7 chunk capacity, 8 class start,
// 9 current chunk length, 10/11 ignore_index low/high.
@compute @workgroup_size(16,16,1)
fn linear_ce_project(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);let rows=p(4u);let features=p(5u);let vocabulary=p(6u);
  let columns=p(9u);let column_tiles=(columns+15u)/16u;
  if(group>=((rows+15u)/16u)*column_tiles){return;}
  let row=(group/column_tiles)*16u+lid.y;let column=(group%column_tiles)*16u+lid.x;
  let local=lid.y*16u+lid.x;var total=0.0;
  for(var block=0u;block<(features+15u)/16u;block++){
    let h_feature=block*16u+lid.x;let w_feature=block*16u+lid.y;
    tile_a[local]=0.0;tile_b[local]=0.0;
    if(row<rows && h_feature<features){tile_a[local]=value(0u,row*features+h_feature);}
    if(column<columns && w_feature<features){tile_b[local]=value(1u,w_feature*vocabulary+p(8u)+column);}
    workgroupBarrier();
    for(var j=0u;j<16u;j++){total+=tile_a[lid.y*16u+j]*tile_b[j*16u+lid.x];}
    workgroupBarrier();
  }
  if(row<rows && column<columns){put(row*p(7u)+column,total+value(2u,p(8u)+column));}
}
var<workgroup> linear_flags:array<u32,64>;
@compute @workgroup_size(64,1,1)
fn linear_ce_rows(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let row=group_index(wid);if(row>=p(4u)){return;}
  let lane=lid.x;let origin=row*p(7u);var largest=bitcast<f32>(0xff7fffffu);var bad=0u;
  for(var column=lane;column<p(9u);column+=64u){
    let bits=a[origin+column];
    if((bits&0x7f800000u)==0x7f800000u){bad=1u;}
    else{largest=max(largest,bitcast<f32>(bits));}
  }
  reduce_a[lane]=largest;linear_flags[lane]=bad;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){reduce_a[lane]=max(reduce_a[lane],reduce_a[lane+step]);linear_flags[lane]|=linear_flags[lane+step];}
    workgroupBarrier();
  }
  if(lane==0u){
    var old_m=bitcast<f32>(0xff7fffffu);var old_sum=0.0;
    if(p(8u)!=0u){old_m=bitcast<f32>(result[4u*row]);old_sum=bitcast<f32>(result[4u*row+1u]);}
    shared_m=max(old_m,reduce_a[0]);shared_alpha=old_sum*exp(old_m-shared_m);
  }
  workgroupBarrier();var total=0.0;
  for(var column=lane;column<p(9u);column+=64u){
    let bits=a[origin+column];
    if((bits&0x7f800000u)!=0x7f800000u){total+=exp(bitcast<f32>(bits)-shared_m);}
  }
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){
    var previous_bad=0u;var selected=0.0;
    if(p(8u)!=0u){previous_bad=result[4u*row+3u];selected=bitcast<f32>(result[4u*row+2u]);}
    let id=b[2u*row];let ignored=id==p(10u) && b[2u*row+1u]==p(11u);
    if(!ignored && id>=p(8u) && id-p(8u)<p(9u)){selected=value(0u,origin+id-p(8u));}
    put(4u*row,shared_m);put(4u*row+1u,shared_alpha+reduce_a[0]);put(4u*row+2u,selected);
    result[4u*row+3u]=previous_bad|linear_flags[0];
  }
}
@compute @workgroup_size(64,1,1)
fn linear_ce_summary(@builtin(local_invocation_id) lid:vec3<u32>){
  let lane=lid.x;var valid=0u;var bad=0u;
  for(var row=lane;row<p(4u);row+=64u){
    if(b[2u*row]!=p(10u) || b[2u*row+1u]!=p(11u)){valid++;}
    bad|=a[4u*row+3u];
  }
  reduce_n[lane]=valid;linear_flags[lane]=bad;workgroupBarrier();
  for(var step=32u;step>0u;step/=2u){
    if(lane<step){reduce_n[lane]+=reduce_n[lane+step];linear_flags[lane]|=linear_flags[lane+step];}
    workgroupBarrier();
  }
  var total=0.0;
  if(reduce_n[0]!=0u && linear_flags[0]==0u){
    for(var row=lane;row<p(4u);row+=64u){
      if(b[2u*row]==p(10u) && b[2u*row+1u]==p(11u)){continue;}
      let maximum=value(0u,4u*row);let selected=value(0u,4u*row+2u);
      let denominator=f32(reduce_n[0]);let delta=maximum-selected;var contribution=delta/denominator;
      // Preserve cancellation for ordinary offsets; only split the difference
      // when the intermediate subtraction overflows but its mean may fit.
      if((bitcast<u32>(delta)&0x7f800000u)==0x7f800000u){contribution=maximum/denominator-selected/denominator;}
      total+=contribution+log(value(0u,4u*row+1u))/denominator;
    }
  }
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){
    put(0u,reduce_a[0]);result[1]=reduce_n[0];result[2]=linear_flags[0];
    if((bitcast<u32>(reduce_a[0])&0x7f800000u)==0x7f800000u){result[2]|=2u;}
  }
}
// The chunk is mutated in place: it is bound only as the writable result,
// never simultaneously as a readonly operand. Labels remain exact two-word i64.
@compute @workgroup_size(64,1,1)
fn linear_ce_dlogits(@builtin(global_invocation_id) gid:vec3<u32>){
  let i=global_index(gid);if(i>=p(1u)){return;}
  let row=i/p(7u);let column=i%p(7u);if(column>=p(9u)){return;}
  let id=b[2u*row];let ignored=id==p(10u) && b[2u*row+1u]==p(11u);let valid=c[1];
  if(ignored || valid==0u){put(i,0.0);return;}
  let probability=exp(bitcast<f32>(result[i])-value(0u,4u*row))/value(0u,4u*row+1u);
  let indicator=select(0.0,1.0,id==p(8u)+column);
  put(i,(probability-indicator)*(value(3u,0u)/f32(valid)));
}
@compute @workgroup_size(16,16,1)
fn linear_ce_grad_hidden(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);let rows=p(4u);let features=p(5u);let vocabulary=p(6u);let columns=p(9u);
  let feature_tiles=(features+15u)/16u;if(group>=((rows+15u)/16u)*feature_tiles){return;}
  let row=(group/feature_tiles)*16u+lid.y;let feature=(group%feature_tiles)*16u+lid.x;
  let local=lid.y*16u+lid.x;var total=0.0;
  for(var block=0u;block<(columns+15u)/16u;block++){
    let left_column=block*16u+lid.x;let right_column=block*16u+lid.y;
    tile_a[local]=0.0;tile_b[local]=0.0;
    if(row<rows && left_column<columns){tile_a[local]=value(0u,row*p(7u)+left_column);}
    if(feature<features && right_column<columns){tile_b[local]=value(1u,feature*vocabulary+p(8u)+right_column);}
    workgroupBarrier();
    for(var j=0u;j<16u;j++){total+=tile_a[lid.y*16u+j]*tile_b[j*16u+lid.x];}
    workgroupBarrier();
  }
  if(row<rows && feature<features){
    let i=row*features+feature;var previous=0.0;
    if(p(8u)!=0u){previous=bitcast<f32>(result[i]);}
    put(i,previous+total);
  }
}
@compute @workgroup_size(16,16,1)
fn linear_ce_grad_weight(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let group=group_index(wid);let rows=p(4u);let features=p(5u);let vocabulary=p(6u);let columns=p(9u);
  let column_tiles=(columns+15u)/16u;if(group>=((features+15u)/16u)*column_tiles){return;}
  let feature=(group/column_tiles)*16u+lid.y;let column=(group%column_tiles)*16u+lid.x;
  let local=lid.y*16u+lid.x;var total=0.0;
  for(var block=0u;block<(rows+15u)/16u;block++){
    let left_row=block*16u+lid.x;let right_row=block*16u+lid.y;
    tile_a[local]=0.0;tile_b[local]=0.0;
    if(feature<features && left_row<rows){tile_a[local]=value(0u,left_row*features+feature);}
    if(column<columns && right_row<rows){tile_b[local]=value(1u,right_row*p(7u)+column);}
    workgroupBarrier();
    for(var j=0u;j<16u;j++){total+=tile_a[lid.y*16u+j]*tile_b[j*16u+lid.x];}
    workgroupBarrier();
  }
  if(feature<features && column<columns){put(feature*vocabulary+p(8u)+column,total);}
}
@compute @workgroup_size(64,1,1)
fn linear_ce_grad_bias(@builtin(workgroup_id) wid:vec3<u32>,@builtin(local_invocation_id) lid:vec3<u32>){
  let column=group_index(wid);if(column>=p(9u)){return;}
  let lane=lid.x;var total=0.0;
  for(var row=lane;row<p(4u);row+=64u){total+=value(0u,row*p(7u)+column);}
  reduce_a[lane]=total;reduce_b[lane]=0.0;sum_pair(lane);
  if(lane==0u){put(p(8u)+column,reduce_a[0]);}
}
