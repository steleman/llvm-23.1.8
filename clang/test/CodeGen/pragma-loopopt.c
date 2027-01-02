// "#pragma loopopt": what it says reaches the loops as metadata, the
// functions as attributes and the allocations as metadata of the calls.
//
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -O1 -funroll-loops -disable-llvm-passes \
// RUN:   -flto-loop-fusion -farray-remapping -emit-llvm -o - %s | FileCheck %s

void *malloc(unsigned long);
double *array, *other;

// Inside a function: the next loop.
// CHECK-LABEL: define{{.*}} void @next_loop(
// CHECK: br label %{{.*}}, !llvm.loop [[SPLIT:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[PLAIN:![0-9]+]]
void next_loop(int *x, int n) {
#pragma loopopt split unroll_remainder(table) unroll_min_trip(32)
  for (int i = 0; i < n; i++)
    x[i]++;
  for (int i = 0; i < n; i++)
    x[i]--;
}

// Outside: the next function, and the loops in it.
// CHECK-LABEL: define{{.*}} void @next_function(
// CHECK-SAME: [[FUSE:#[0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[UNFOLD:![0-9]+]]
#pragma loopopt fuse unfold unconditional_stores
void next_function(int *x, int n) {
  while (n--)
    x[n]++;
}

// A region.
#pragma loopopt push nosplit nofuse
// CHECK-LABEL: define{{.*}} void @in_region(
// CHECK-SAME: [[NOFUSE:#[0-9]+]]
// CHECK: br i1 {{.*}}, !llvm.loop [[NOSPLIT:![0-9]+]]
void in_region(int *x, int n) {
  do
    x[n]++;
  while (--n);
}
#pragma loopopt push nounfold unroll_remainder(binary)
// The inner region adds to the outer one.
// CHECK-LABEL: define{{.*}} void @in_inner_region(
// CHECK: br label %{{.*}}, !llvm.loop [[INNER:![0-9]+]]
void in_inner_region(int *x, int n) {
  for (int i = 0; i < n; i++)
    x[i]++;
}
#pragma loopopt pop
#pragma loopopt pop

// After the regions nothing is said.
// CHECK-LABEL: define{{.*}} void @after(
// CHECK-NOT: loopopt
// CHECK: br label %{{.*}}, !llvm.loop [[AFTER:![0-9]+]]
void after(int *x, int n) {
  for (int i = 0; i < n; i++)
    x[i]++;
}

// The allocations of the next statement, and of the next function.
// CHECK-LABEL: define{{.*}} void @allocate(
// CHECK: call{{.*}} @malloc({{.*}}){{.*}}, !loopopt.remap
// CHECK: call{{.*}} @malloc({{.*}}){{.*}}, !loopopt.noremap
// CHECK: call{{.*}} @malloc(
// CHECK-NOT: !loopopt
// CHECK: ret void
void allocate(int n) {
#pragma loopopt remap
  array = malloc(n * 8);
#pragma loopopt noremap
  other = malloc(n * 8);
  other = malloc(n * 16);
}
// CHECK-LABEL: define{{.*}} void @allocate_all(
// CHECK: call{{.*}} @malloc({{.*}}){{.*}}, !loopopt.remap
// CHECK: call{{.*}} @malloc({{.*}}){{.*}}, !loopopt.remap
#pragma loopopt remap
void allocate_all(int n) {
  array = malloc(n * 8);
  other = malloc(n * 8);
}

// A loop nest.
// CHECK-LABEL: define{{.*}} void @nest(
// CHECK: br label %{{.*}}, !llvm.loop [[INNERMOST:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[OUTER:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[INNERMOST2:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[NOTOUTER:![0-9]+]]
void nest(double (*restrict c)[100], double (*restrict a)[100], int n) {
#pragma loopopt interchange
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      c[j][i] += a[j][i];
#pragma loopopt nointerchange
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      c[j][i] += a[j][i];
}

// Loop nests to fuse with one another.
// CHECK-LABEL: define{{.*}} void @groups(
// CHECK: br label %{{.*}}, !llvm.loop [[GROUP3A:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[GROUP3B:![0-9]+]]
void groups(double *restrict c, double *restrict a, int n) {
#pragma loopopt fuse_group(3)
  for (int i = 0; i < n; i++)
    c[i] += a[i];
#pragma loopopt fuse_group(3)
  for (int i = 0; i < n; i++)
    c[i] *= a[i];
}

// Polly for one loop nest, and a nest that Polly leaves alone.
// CHECK-LABEL: define{{.*}} void @polyhedral(
// CHECK: br label %{{.*}}, !llvm.loop [[POLYINNER:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[POLY:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[NOPOLYINNER:![0-9]+]]
// CHECK: br label %{{.*}}, !llvm.loop [[NOPOLY:![0-9]+]]
void polyhedral(double (*restrict c)[100], double (*restrict a)[100], int n) {
#pragma loopopt polyhedral
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      c[j][i] += a[j][i];
#pragma loopopt nopolyhedral
  for (int i = 0; i < n; i++)
    for (int j = 0; j < n; j++)
      c[j][i] += a[j][i];
}

// GCC's item is accepted and does nothing here.
// CHECK-LABEL: define{{.*}} void @gcc_item(
// CHECK: br label %{{.*}}, !llvm.loop [[GCC:![0-9]+]]
void gcc_item(int *x, int n) {
#pragma loopopt overlap_checks(32)
  for (int i = 0; i < n; i++)
    x[i]++;
}

// CHECK-DAG: attributes [[FUSE]] = { {{.*}}"loopopt-fuse"{{.*}}"unconditional-stores"
// CHECK-DAG: attributes [[NOFUSE]] = { {{.*}}"loopopt-nofuse"

// CHECK-DAG: [[SPLIT]] = distinct !{[[SPLIT]], {{.*}}[[MD_TABLE:![0-9]+]], [[MD_TRIP:![0-9]+]], [[MD_SPLIT:![0-9]+]]}
// CHECK-DAG: [[MD_TABLE]] = !{!"llvm.loop.unroll.remainder", !"table"}
// CHECK-DAG: [[MD_TRIP]] = !{!"llvm.loop.unroll.runtime.min_trip", i32 32}
// CHECK-DAG: [[MD_SPLIT]] = !{!"llvm.loop.split.enable"}
// CHECK-DAG: [[PLAIN]] = distinct !{[[PLAIN]], [[MP:![0-9]+]]}
// CHECK-DAG: [[UNFOLD]] = distinct !{[[UNFOLD]], {{.*}}[[MD_UNFOLD:![0-9]+]], [[MD_STORES:![0-9]+]]}
// CHECK-DAG: [[MD_UNFOLD]] = !{!"llvm.loop.unfold.enable"}
// CHECK-DAG: [[MD_STORES]] = !{!"llvm.loop.unconditional_stores.enable"}
// CHECK-DAG: [[NOSPLIT]] = distinct !{[[NOSPLIT]], {{.*}}[[MD_NOSPLIT:![0-9]+]]}
// CHECK-DAG: [[MD_NOSPLIT]] = !{!"llvm.loop.split.disable"}
// CHECK-DAG: [[INNER]] = distinct !{[[INNER]], {{.*}}[[MD_BINARY:![0-9]+]], [[MD_NOSPLIT]], [[MD_NOUNFOLD:![0-9]+]]}
// CHECK-DAG: [[MD_BINARY]] = !{!"llvm.loop.unroll.remainder", !"binary"}
// CHECK-DAG: [[MD_NOUNFOLD]] = !{!"llvm.loop.unfold.disable"}
// CHECK-DAG: [[AFTER]] = distinct !{[[AFTER]], [[MP]]}
// CHECK-DAG: [[OUTER]] = distinct !{[[OUTER]], {{.*}}[[MD_IC:![0-9]+]]}
// CHECK-DAG: [[MD_IC]] = !{!"llvm.loop.interchange.enable"}
// CHECK-DAG: [[NOTOUTER]] = distinct !{[[NOTOUTER]], {{.*}}[[MD_NOIC:![0-9]+]]}
// CHECK-DAG: [[MD_NOIC]] = !{!"llvm.loop.interchange.disable"}
// CHECK-DAG: [[GROUP3A]] = distinct !{[[GROUP3A]], {{.*}}[[MD_GROUP3:![0-9]+]]}
// CHECK-DAG: [[GROUP3B]] = distinct !{[[GROUP3B]], {{.*}}[[MD_GROUP3]]}
// CHECK-DAG: [[MD_GROUP3]] = !{!"llvm.loop.fuse.group", i32 3}
// CHECK-DAG: [[POLY]] = distinct !{[[POLY]], {{.*}}[[MD_POLY:![0-9]+]]}
// CHECK-DAG: [[MD_POLY]] = !{!"llvm.loop.polyhedral.enable"}
// CHECK-DAG: [[NOPOLY]] = distinct !{[[NOPOLY]], {{.*}}[[MD_NOPOLY:![0-9]+]]}
// CHECK-DAG: [[MD_NOPOLY]] = !{!"llvm.loop.polyhedral.disable"}
// CHECK-DAG: [[GCC]] = distinct !{[[GCC]], [[MP]]}
