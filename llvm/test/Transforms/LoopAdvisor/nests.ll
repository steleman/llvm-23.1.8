; The report of the loop advisor on loop nests that follow one another:
; the ways to group them into fused nests, and what the sizes of the caches
; say of each.
;
;   for (i) for (j) a[i][j] = b[i][j] * 2.0 + 1.0;
;   for (i) for (j) c[i][j] = a[i][j] * a[i][j];
;   for (i) for (j) d[i][j] = c[i][j] + b[i][j];
;
; RUN: opt -passes=loop-advisor -disable-output %s 2>&1 | FileCheck %s

; CHECK: Loop nests in a row: worth trying
; CHECK-NEXT: In kernel, 3 loop nests follow one another:
; CHECK-NEXT: nest 1 ({{.*}}): 3000 x 3000 iterations; reads b (68 MB); writes a (68 MB);
; CHECK-NEXT: nest 2 ({{.*}}): 3000 x 3000 iterations; reads a (68 MB); writes c (68 MB);
; CHECK-NEXT: nest 3 ({{.*}}): 3000 x 3000 iterations; reads c (68 MB); reads b (68 MB); writes d (68 MB);
; CHECK-NEXT: Ways to group them, other than as they are:
; Every array comes through the cache once if all three are one nest, and
; the array that two nests share comes through once if those two are.
; CHECK-NEXT: {1 2 3}: worth trying, 274 MB come through the cache where apart 480 MB do
; CHECK-NEXT: {1} {2 3}: worth trying, 411 MB come through the cache where apart 480 MB do
; CHECK-NEXT: {1 2} {3}: worth trying, 411 MB come through the cache where apart 480 MB do
; CHECK-NEXT: In the source: "#pragma loopopt fuse_group(1)" in front of each nest of a group,

@b = global [3000 x [3000 x double]] zeroinitializer, align 16
@a = global [3000 x [3000 x double]] zeroinitializer, align 16
@c = global [3000 x [3000 x double]] zeroinitializer, align 16
@d = global [3000 x [3000 x double]] zeroinitializer, align 16
define void @kernel() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.cond.cleanup3
  %indvars.iv99 = phi i64 [ 0, %entry ], [ %indvars.iv.next100, %for.cond.cleanup3 ]
  %arrayidx = getelementptr inbounds nuw [24000 x i8], ptr @b, i64 %indvars.iv99
  %arrayidx8 = getelementptr inbounds nuw [24000 x i8], ptr @a, i64 %indvars.iv99
  br label %for.body4

for.cond.cleanup3:                                ; preds = %for.body4
  %indvars.iv.next100 = add nuw nsw i64 %indvars.iv99, 1
  %exitcond102.not = icmp eq i64 %indvars.iv.next100, 3000
  br i1 %exitcond102.not, label %for.cond20.preheader, label %for.cond1.preheader

for.body4:                                        ; preds = %for.cond1.preheader, %for.body4
  %indvars.iv = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next, %for.body4 ]
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %indvars.iv
  %0 = load double, ptr %arrayidx6, align 8
  %1 = tail call double @llvm.fmuladd.f64(double %0, double 2.000000e+00, double 1.000000e+00)
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx8, i64 %indvars.iv
  store double %1, ptr %arrayidx10, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 3000
  br i1 %exitcond.not, label %for.cond.cleanup3, label %for.body4

for.cond20.preheader:                             ; preds = %for.cond.cleanup3, %for.cond.cleanup22
  %indvars.iv107 = phi i64 [ %indvars.iv.next108, %for.cond.cleanup22 ], [ 0, %for.cond.cleanup3 ]
  %arrayidx25 = getelementptr inbounds nuw [24000 x i8], ptr @a, i64 %indvars.iv107
  %arrayidx33 = getelementptr inbounds nuw [24000 x i8], ptr @c, i64 %indvars.iv107
  br label %for.body23

for.cond.cleanup22:                               ; preds = %for.body23
  %indvars.iv.next108 = add nuw nsw i64 %indvars.iv107, 1
  %exitcond110.not = icmp eq i64 %indvars.iv.next108, 3000
  br i1 %exitcond110.not, label %for.cond48.preheader, label %for.cond20.preheader

for.body23:                                       ; preds = %for.cond20.preheader, %for.body23
  %indvars.iv103 = phi i64 [ 0, %for.cond20.preheader ], [ %indvars.iv.next104, %for.body23 ]
  %arrayidx27 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx25, i64 %indvars.iv103
  %2 = load double, ptr %arrayidx27, align 8
  %mul = fmul double %2, %2
  %arrayidx35 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx33, i64 %indvars.iv103
  store double %mul, ptr %arrayidx35, align 8
  %indvars.iv.next104 = add nuw nsw i64 %indvars.iv103, 1
  %exitcond106.not = icmp eq i64 %indvars.iv.next104, 3000
  br i1 %exitcond106.not, label %for.cond.cleanup22, label %for.body23

for.cond48.preheader:                             ; preds = %for.cond.cleanup22, %for.cond.cleanup50
  %indvars.iv115 = phi i64 [ %indvars.iv.next116, %for.cond.cleanup50 ], [ 0, %for.cond.cleanup22 ]
  %arrayidx53 = getelementptr inbounds nuw [24000 x i8], ptr @c, i64 %indvars.iv115
  %arrayidx57 = getelementptr inbounds nuw [24000 x i8], ptr @b, i64 %indvars.iv115
  %arrayidx61 = getelementptr inbounds nuw [24000 x i8], ptr @d, i64 %indvars.iv115
  br label %for.body51

for.cond.cleanup45:                               ; preds = %for.cond.cleanup50
  ret void

for.cond.cleanup50:                               ; preds = %for.body51
  %indvars.iv.next116 = add nuw nsw i64 %indvars.iv115, 1
  %exitcond118.not = icmp eq i64 %indvars.iv.next116, 3000
  br i1 %exitcond118.not, label %for.cond.cleanup45, label %for.cond48.preheader

for.body51:                                       ; preds = %for.cond48.preheader, %for.body51
  %indvars.iv111 = phi i64 [ 0, %for.cond48.preheader ], [ %indvars.iv.next112, %for.body51 ]
  %arrayidx55 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx53, i64 %indvars.iv111
  %3 = load double, ptr %arrayidx55, align 8
  %arrayidx59 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx57, i64 %indvars.iv111
  %4 = load double, ptr %arrayidx59, align 8
  %add = fadd double %3, %4
  %arrayidx63 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx61, i64 %indvars.iv111
  store double %add, ptr %arrayidx63, align 8
  %indvars.iv.next112 = add nuw nsw i64 %indvars.iv111, 1
  %exitcond114.not = icmp eq i64 %indvars.iv.next112, 3000
  br i1 %exitcond114.not, label %for.cond.cleanup50, label %for.body51
}
