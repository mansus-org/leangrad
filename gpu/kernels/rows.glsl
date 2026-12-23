// rows.glsl: shared by the row-wise kernels (softmax, rmsnorm, cross_entropy).
// Include it after common.glsl.
//
// A row-wise kernel uses ONE WORKGROUP PER ROW: workgroup w handles row w,
// and its 64 threads split the row's columns: thread t takes columns t, t + 64,
// t + 128, ... Many row ops need a number computed from the whole row (its
// maximum, its sum, its root mean square), so each thread first reduces its
// own columns to one value, then `rowSum` / `rowMax` combine the 64 values
// through shared memory in a tree of log2(64) = 6 rounds (as in sum.comp).
// Every thread gets the result.
#ifndef ROW_THREADS  // a kernel may define a bigger workgroup before the include
#define ROW_THREADS 64
#endif
layout(local_size_x = ROW_THREADS) in;

shared float rowScratch[ROW_THREADS];

float rowSum(float x) {
  uint t = gl_LocalInvocationID.x;
  rowScratch[t] = x;
  barrier();
  for (uint s = ROW_THREADS / 2; s > 0; s >>= 1) {
    if (t < s) rowScratch[t] += rowScratch[t + s];
    barrier();
  }
  float total = rowScratch[0];
  barrier();  // everyone has read the total before rowScratch is reused
  return total;
}

float rowMax(float x) {
  uint t = gl_LocalInvocationID.x;
  rowScratch[t] = x;
  barrier();
  for (uint s = ROW_THREADS / 2; s > 0; s >>= 1) {
    if (t < s) rowScratch[t] = max(rowScratch[t], rowScratch[t + s]);
    barrier();
  }
  float result = rowScratch[0];
  barrier();
  return result;
}

#define MINUS_INFINITY (-3.402823e38)  // the most negative float: max() never picks it
