; A sum of the innermost loop that begins with a value of its own:
;
;   for (i) for (j) { c[i][j] = 0; for (k) c[i][j] += a[i][k] * b[k][j]; }
;
; The statement that sets the start stands between the loops. It gets a
; loop nest of its own, in front, and the loops of the sum can then change
; places.
;
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -loop-interchange-distribute-start=false \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s --check-prefix=OFF
;
; Where no loops change places, the nest is as it was, to the letter: what
; was done to it is undone.
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   | llvm-extract -S --func=carried --func=good_order -o %t.on
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -loop-interchange-distribute-start=false \
; RUN:   | llvm-extract -S --func=carried --func=good_order -o %t.off
; RUN: diff %t.on %t.off

; Two of the four nests: zero_then_add and scale_then_add.
; CHECK: remark: {{.*}}Loop interchanged with enclosing loop.
; CHECK: remark: {{.*}}Loop interchanged with enclosing loop.
; CHECK-NOT: remark:
; OFF-NOT: remark:

; The sum was in a register, and its start was 0.
; CHECK-LABEL: define void @zero_then_add(
; The loop nest of the start has two loops and the store.
; CHECK: for.body4.start:
; CHECK-NOT: phi double
; CHECK: store double 0.000000e+00, ptr %arrayidx6.start
; CHECK-NEXT: br label %for.cond.cleanup9.start
; The loop nest of the sum has it in memory.
; CHECK: entry.split:
; CHECK-NOT: phi double
; CHECK: %[[SUM:.*]] = load double, ptr %arrayidx6
; CHECK: %[[NEXT:.*]] = fadd double %[[SUM]],
; CHECK-NEXT: store double %[[NEXT]], ptr %arrayidx6
; OFF-LABEL: define void @zero_then_add(
; OFF-NOT: .start:
; OFF: phi double [ 0.000000e+00,

; The start is computed from what the place held: "d[i][j] *= beta".
; CHECK-LABEL: define void @scale_then_add(
; CHECK: for.body4.start:
; CHECK: %[[OLD:.*]] = load double, ptr %arrayidx6.start
; CHECK-NEXT: %[[SCALED:.*]] = fmul double %beta, %[[OLD]]
; CHECK: store double %[[SCALED]], ptr %arrayidx6.start
; CHECK: entry.split:
; CHECK-NOT: phi double
; CHECK-NOT: fmul double {{.*}}%beta

; The start of an element reads the sum of the element before it, so it
; cannot run in front of all the sums.
; CHECK-LABEL: define void @carried(
; CHECK-NOT: .start:
; CHECK: phi double

; The loops are in the better order already: the start is given a loop
; nest, no loops change places, and the nest is put back.
; CHECK-LABEL: define void @good_order(
; CHECK-NOT: .start:
; CHECK: phi double [ 1.000000e+00,

; ModuleID = '<stdin>'
@c = global [100 x [100 x double]] zeroinitializer, align 16
@a = global [100 x [100 x double]] zeroinitializer, align 16
@b = global [100 x [100 x double]] zeroinitializer, align 16
@d = global [100 x [100 x double]] zeroinitializer, align 16
define void @zero_then_add() {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv50 = phi i64 [ 0, %entry ], [ %indvars.iv.next51, %for.cond.cleanup3 ]
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @c, i64 %indvars.iv50
  %arrayidx12 = getelementptr inbounds nuw [800 x i8], ptr @a, i64 %indvars.iv50
  br label %for.body4
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond.cleanup3:                                ; preds = %for.cond.cleanup9
  %indvars.iv.next51 = add nuw nsw i64 %indvars.iv50, 1
  %exitcond53.not = icmp eq i64 %indvars.iv.next51, 100
  br i1 %exitcond53.not, label %for.cond.cleanup, label %for.cond1.preheader
for.body4:                                        ; preds = %for.cond.cleanup9, %for.cond1.preheader
  %indvars.iv46 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next47, %for.cond.cleanup9 ]
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %indvars.iv46
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv46
  br label %for.body10
for.cond.cleanup9:                                ; preds = %for.body10
  store double %add, ptr %arrayidx6, align 8
  %indvars.iv.next47 = add nuw nsw i64 %indvars.iv46, 1
  %exitcond49.not = icmp eq i64 %indvars.iv.next47, 100
  br i1 %exitcond49.not, label %for.cond.cleanup3, label %for.body4
for.body10:                                       ; preds = %for.body10, %for.body4
  %indvars.iv = phi i64 [ 0, %for.body4 ], [ %indvars.iv.next, %for.body10 ]
  %add4041 = phi double [ 0.000000e+00, %for.body4 ], [ %add, %for.body10 ]
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx12, i64 %indvars.iv
  %0 = load double, ptr %arrayidx14, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %indvars.iv
  %1 = load double, ptr %gep, align 8
  %mul = fmul double %0, %1
  %add = fadd double %add4041, %mul
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup9, label %for.body10
}
define void @scale_then_add(double %beta) {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv51 = phi i64 [ 0, %entry ], [ %indvars.iv.next52, %for.cond.cleanup3 ]
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @d, i64 %indvars.iv51
  %arrayidx12 = getelementptr inbounds nuw [800 x i8], ptr @c, i64 %indvars.iv51
  br label %for.body4
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond.cleanup3:                                ; preds = %for.cond.cleanup9
  %indvars.iv.next52 = add nuw nsw i64 %indvars.iv51, 1
  %exitcond54.not = icmp eq i64 %indvars.iv.next52, 100
  br i1 %exitcond54.not, label %for.cond.cleanup, label %for.cond1.preheader
for.body4:                                        ; preds = %for.cond.cleanup9, %for.cond1.preheader
  %indvars.iv47 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next48, %for.cond.cleanup9 ]
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %indvars.iv47
  %0 = load double, ptr %arrayidx6, align 8
  %mul = fmul double %beta, %0
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv47
  br label %for.body10
for.cond.cleanup9:                                ; preds = %for.body10
  store double %add, ptr %arrayidx6, align 8
  %indvars.iv.next48 = add nuw nsw i64 %indvars.iv47, 1
  %exitcond50.not = icmp eq i64 %indvars.iv.next48, 100
  br i1 %exitcond50.not, label %for.cond.cleanup3, label %for.body4
for.body10:                                       ; preds = %for.body10, %for.body4
  %indvars.iv = phi i64 [ 0, %for.body4 ], [ %indvars.iv.next, %for.body10 ]
  %add4142 = phi double [ %mul, %for.body4 ], [ %add, %for.body10 ]
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx12, i64 %indvars.iv
  %1 = load double, ptr %arrayidx14, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %indvars.iv
  %2 = load double, ptr %gep, align 8
  %mul19 = fmul double %1, %2
  %add = fadd double %add4142, %mul19
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup9, label %for.body10
}
define void @carried() {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv55 = phi i64 [ 0, %entry ], [ %indvars.iv.next56, %for.cond.cleanup3 ]
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @c, i64 %indvars.iv55
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @a, i64 %indvars.iv55
  br label %for.body4
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond.cleanup3:                                ; preds = %for.cond.cleanup13
  %indvars.iv.next56 = add nuw nsw i64 %indvars.iv55, 1
  %exitcond58.not = icmp eq i64 %indvars.iv.next56, 100
  br i1 %exitcond58.not, label %for.cond.cleanup, label %for.cond1.preheader
for.body4:                                        ; preds = %for.cond.cleanup13, %for.cond1.preheader
  %indvars.iv51 = phi i64 [ 1, %for.cond1.preheader ], [ %indvars.iv.next52, %for.cond.cleanup13 ]
  %0 = getelementptr [8 x i8], ptr %arrayidx, i64 %indvars.iv51
  %arrayidx6 = getelementptr i8, ptr %0, i64 -8
  %1 = load double, ptr %arrayidx6, align 8
  %mul = fmul double %1, 5.000000e-01
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv51
  br label %for.body14
for.cond.cleanup13:                               ; preds = %for.body14
  store double %add, ptr %0, align 8
  %indvars.iv.next52 = add nuw nsw i64 %indvars.iv51, 1
  %exitcond54.not = icmp eq i64 %indvars.iv.next52, 100
  br i1 %exitcond54.not, label %for.cond.cleanup3, label %for.body4
for.body14:                                       ; preds = %for.body14, %for.body4
  %indvars.iv = phi i64 [ 0, %for.body4 ], [ %indvars.iv.next, %for.body14 ]
  %2 = phi double [ %mul, %for.body4 ], [ %add, %for.body14 ]
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %indvars.iv
  %3 = load double, ptr %arrayidx18, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %indvars.iv
  %4 = load double, ptr %gep, align 8
  %mul23 = fmul double %3, %4
  %add = fadd double %2, %mul23
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup13, label %for.body14
}
define void @good_order() {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv50 = phi i64 [ 0, %entry ], [ %indvars.iv.next51, %for.cond.cleanup3 ]
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @c, i64 %indvars.iv50
  br label %for.body4
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond.cleanup3:                                ; preds = %for.cond.cleanup9
  %indvars.iv.next51 = add nuw nsw i64 %indvars.iv50, 1
  %exitcond53.not = icmp eq i64 %indvars.iv.next51, 100
  br i1 %exitcond53.not, label %for.cond.cleanup, label %for.cond1.preheader
for.body4:                                        ; preds = %for.cond.cleanup9, %for.cond1.preheader
  %indvars.iv46 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next47, %for.cond.cleanup9 ]
  %arrayidx6 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %indvars.iv46
  %arrayidx12 = getelementptr inbounds nuw [800 x i8], ptr @a, i64 %indvars.iv46
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @b, i64 %indvars.iv46
  br label %for.body10
for.cond.cleanup9:                                ; preds = %for.body10
  store double %add, ptr %arrayidx6, align 8
  %indvars.iv.next47 = add nuw nsw i64 %indvars.iv46, 1
  %exitcond49.not = icmp eq i64 %indvars.iv.next47, 100
  br i1 %exitcond49.not, label %for.cond.cleanup3, label %for.body4
for.body10:                                       ; preds = %for.body10, %for.body4
  %indvars.iv = phi i64 [ 0, %for.body4 ], [ %indvars.iv.next, %for.body10 ]
  %add4041 = phi double [ 1.000000e+00, %for.body4 ], [ %add, %for.body10 ]
  %arrayidx14 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx12, i64 %indvars.iv
  %0 = load double, ptr %arrayidx14, align 8
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %indvars.iv
  %1 = load double, ptr %arrayidx18, align 8
  %mul = fmul double %0, %1
  %add = fadd double %add4041, %mul
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup9, label %for.body10
}
