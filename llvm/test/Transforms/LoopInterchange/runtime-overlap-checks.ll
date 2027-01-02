; A loop nest whose arrays are plain pointers: nothing says that they are
; apart, so nothing can be said of the order of its iterations.
;
;   void product(double *c, double *a, double *b) {
;     for (i) for (j) for (k) c[i*100+j] += a[i*100+k] * b[k*100+j];
;   }
;
; The nest gets a version in which they are apart, its loops are
; interchanged there, and a test in front compares the ranges of addresses
; that the nest uses of each array. A copy of the nest as it was runs if
; two of them overlap.
;
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -loop-interchange-runtime-overlap-checks=false \
; RUN:   -pass-remarks=loop-interchange 2>&1 | FileCheck %s --check-prefix=OFF
;
; Where no loops change places the nest has one version again, and is as
; it was to the letter.
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   | llvm-extract -S --func=good_order -o %t.on
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   -loop-interchange-runtime-overlap-checks=false \
; RUN:   | llvm-extract -S --func=good_order -o %t.off
; RUN: diff %t.on %t.off

; CHECK: remark: {{.*}}Loop interchanged with enclosing loop.
; CHECK: remark: {{.*}}Loop interchanged with enclosing loop.
; CHECK-NOT: remark:
; OFF-NOT: remark:
; OFF-NOT: .overlap

; c is written, so it is compared with a and with b; a and b are only
; read and are not compared with each other. 79,992 is the 9,999 elements
; from the first to the last; the 8 bytes of the last are added.
; CHECK-LABEL: define void @product(
; CHECK:       entry:
; CHECK-DAG:     [[CEND:%.*]] = getelementptr i8, ptr %c, i64 80000
; CHECK-DAG:     [[AEND:%.*]] = getelementptr i8, ptr %a, i64 80000
; CHECK-DAG:     [[BEND:%.*]] = getelementptr i8, ptr %b, i64 80000
; CHECK-DAG:     icmp ule ptr [[CEND]], %a
; CHECK-DAG:     icmp ule ptr [[AEND]], %c
; CHECK-DAG:     icmp ule ptr [[CEND]], %b
; CHECK-DAG:     icmp ule ptr [[BEND]], %c
; CHECK:         br i1 %{{.*}}, label %entry.split, label %entry.split.overlap
; The copy is as the nest was: its sum is in a register, and it has no
; alias scopes.
; CHECK:       for.body8.overlap:
; CHECK:         phi double
; CHECK-NOT:     alias.scope
; CHECK:       entry.split:
; In the nest the loads and the store say which array they belong to.
; CHECK:         load double, ptr {{.*}}!alias.scope [[C:![0-9]+]], !noalias [[AB:![0-9]+]]
; CHECK:         store double {{.*}}!alias.scope [[C]], !noalias [[AB]]

; The sum starts from 0: the start gets a loop nest of its own as well,
; in the version in which the arrays are apart.
; CHECK-LABEL: define void @zero_then_add(
; CHECK:         br i1 %{{.*}}, label %entry.split, label %entry.split.overlap
; CHECK:       for.body4.start:
; CHECK:         store double 0.000000e+00,

; CHECK-LABEL: define void @good_order(
; CHECK-NOT: .overlap
; CHECK-NOT: alias.scope
; CHECK: ret void

; ModuleID = '<stdin>'
define void @product(ptr nofree %c, ptr nofree readonly %a, ptr nofree readonly %b) {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv48 = phi i64 [ 0, %entry ], [ %indvars.iv.next49, %for.cond.cleanup3 ]
  %0 = mul nuw nsw i64 %indvars.iv48, 100
  %invariant.gep55 = getelementptr inbounds nuw [8 x i8], ptr %c, i64 %0
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %0
  br label %for.cond5.preheader
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond5.preheader:                              ; preds = %for.cond.cleanup7, %for.cond1.preheader
  %indvars.iv43 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next44, %for.cond.cleanup7 ]
  %gep56 = getelementptr inbounds nuw [8 x i8], ptr %invariant.gep55, i64 %indvars.iv43
  %arrayidx17.promoted = load double, ptr %gep56, align 8
  %invariant.gep53 = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %indvars.iv43
  br label %for.body8
for.cond.cleanup3:                                ; preds = %for.cond.cleanup7
  %indvars.iv.next49 = add nuw nsw i64 %indvars.iv48, 1
  %exitcond52.not = icmp eq i64 %indvars.iv.next49, 100
  br i1 %exitcond52.not, label %for.cond.cleanup, label %for.cond1.preheader
for.cond.cleanup7:                                ; preds = %for.body8
  %indvars.iv.next44 = add nuw nsw i64 %indvars.iv43, 1
  %exitcond47.not = icmp eq i64 %indvars.iv.next44, 100
  br i1 %exitcond47.not, label %for.cond.cleanup3, label %for.cond5.preheader
for.body8:                                        ; preds = %for.body8, %for.cond5.preheader
  %indvars.iv = phi i64 [ 0, %for.cond5.preheader ], [ %indvars.iv.next, %for.body8 ]
  %add183435 = phi double [ %arrayidx17.promoted, %for.cond5.preheader ], [ %add18, %for.body8 ]
  %gep = getelementptr inbounds nuw [8 x i8], ptr %invariant.gep, i64 %indvars.iv
  %1 = load double, ptr %gep, align 8
  %.idx = mul nuw nsw i64 %indvars.iv, 800
  %gep54 = getelementptr inbounds nuw i8, ptr %invariant.gep53, i64 %.idx
  %2 = load double, ptr %gep54, align 8
  %mul13 = fmul double %1, %2
  %add18 = fadd double %add183435, %mul13
  store double %add18, ptr %gep56, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8
}
define void @zero_then_add(ptr nofree writeonly %c, ptr nofree readonly %a, ptr nofree readonly %b) {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv53 = phi i64 [ 0, %entry ], [ %indvars.iv.next54, %for.cond.cleanup3 ]
  %0 = mul nuw nsw i64 %indvars.iv53, 100
  %invariant.gep60 = getelementptr inbounds nuw [8 x i8], ptr %c, i64 %0
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %0
  br label %for.body4
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond.cleanup3:                                ; preds = %for.cond.cleanup7
  %indvars.iv.next54 = add nuw nsw i64 %indvars.iv53, 1
  %exitcond57.not = icmp eq i64 %indvars.iv.next54, 100
  br i1 %exitcond57.not, label %for.cond.cleanup, label %for.cond1.preheader
for.body4:                                        ; preds = %for.cond.cleanup7, %for.cond1.preheader
  %indvars.iv48 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next49, %for.cond.cleanup7 ]
  %gep61 = getelementptr inbounds nuw [8 x i8], ptr %invariant.gep60, i64 %indvars.iv48
  store double 0.000000e+00, ptr %gep61, align 8
  %invariant.gep58 = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %indvars.iv48
  br label %for.body8
for.cond.cleanup7:                                ; preds = %for.body8
  %indvars.iv.next49 = add nuw nsw i64 %indvars.iv48, 1
  %exitcond52.not = icmp eq i64 %indvars.iv.next49, 100
  br i1 %exitcond52.not, label %for.cond.cleanup3, label %for.body4
for.body8:                                        ; preds = %for.body8, %for.body4
  %indvars.iv = phi i64 [ 0, %for.body4 ], [ %indvars.iv.next, %for.body8 ]
  %1 = phi double [ 0.000000e+00, %for.body4 ], [ %add22, %for.body8 ]
  %gep = getelementptr inbounds nuw [8 x i8], ptr %invariant.gep, i64 %indvars.iv
  %2 = load double, ptr %gep, align 8
  %.idx = mul nuw nsw i64 %indvars.iv, 800
  %gep59 = getelementptr inbounds nuw i8, ptr %invariant.gep58, i64 %.idx
  %3 = load double, ptr %gep59, align 8
  %mul17 = fmul double %2, %3
  %add22 = fadd double %1, %mul17
  store double %add22, ptr %gep61, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8
}
define void @good_order(ptr nofree %c, ptr nofree readonly %a, ptr nofree readonly %b) {
entry:
  br label %for.cond1.preheader
for.cond1.preheader:                              ; preds = %for.cond.cleanup3, %entry
  %indvars.iv47 = phi i64 [ 0, %entry ], [ %indvars.iv.next48, %for.cond.cleanup3 ]
  %arrayidx17.idx = mul nuw nsw i64 %indvars.iv47, 800
  %invariant.gep = getelementptr inbounds nuw i8, ptr %c, i64 %arrayidx17.idx
  br label %for.cond5.preheader
for.cond.cleanup:                                 ; preds = %for.cond.cleanup3
  ret void
for.cond5.preheader:                              ; preds = %for.cond.cleanup7, %for.cond1.preheader
  %indvars.iv41 = phi i64 [ 0, %for.cond1.preheader ], [ %indvars.iv.next42, %for.cond.cleanup7 ]
  %0 = mul nuw nsw i64 %indvars.iv41, 100
  %gep = getelementptr inbounds nuw [8 x i8], ptr %invariant.gep, i64 %indvars.iv41
  %arrayidx17.promoted = load double, ptr %gep, align 8
  br label %for.body8
for.cond.cleanup3:                                ; preds = %for.cond.cleanup7
  %indvars.iv.next48 = add nuw nsw i64 %indvars.iv47, 1
  %exitcond51.not = icmp eq i64 %indvars.iv.next48, 100
  br i1 %exitcond51.not, label %for.cond.cleanup, label %for.cond1.preheader
for.cond.cleanup7:                                ; preds = %for.body8
  %indvars.iv.next42 = add nuw nsw i64 %indvars.iv41, 1
  %exitcond46.not = icmp eq i64 %indvars.iv.next42, 100
  br i1 %exitcond46.not, label %for.cond.cleanup3, label %for.cond5.preheader
for.body8:                                        ; preds = %for.body8, %for.cond5.preheader
  %indvars.iv = phi i64 [ 0, %for.cond5.preheader ], [ %indvars.iv.next, %for.body8 ]
  %add183435 = phi double [ %arrayidx17.promoted, %for.cond5.preheader ], [ %add18, %for.body8 ]
  %1 = add nuw nsw i64 %indvars.iv, %0
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr %a, i64 %1
  %2 = load double, ptr %arrayidx, align 8
  %arrayidx12 = getelementptr inbounds nuw [8 x i8], ptr %b, i64 %1
  %3 = load double, ptr %arrayidx12, align 8
  %mul13 = fmul double %2, %3
  %add18 = fadd double %add183435, %mul13
  store double %add18, ptr %gep, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 100
  br i1 %exitcond.not, label %for.cond.cleanup7, label %for.body8
}
