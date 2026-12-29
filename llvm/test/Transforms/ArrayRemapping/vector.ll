; RUN: opt < %s -S -passes=array-remapping | FileCheck %s

; A vectorizer that ran before made one load and one store of two
; neighbouring elements of a record.  They are not neighbours any more: the
; load and the store are done an element at a time.

declare noalias ptr @malloc(i64)

define ptr @twice(i64 %n) {
; CHECK-LABEL: define ptr @twice(
; CHECK:       loop:
; CHECK-NOT:     load <2 x double>
; CHECK-NOT:     store <2 x double>
; CHECK:         [[I8:%.*]] = shl {{.*}}i64 %i, 3
; CHECK:         [[O1:%.*]] = add {{.*}}i64 [[I8]], 800
; CHECK:         [[O2:%.*]] = add {{.*}}i64 [[I8]], 1600
; CHECK:         [[O3:%.*]] = add {{.*}}i64 [[I8]], 2400
; CHECK:         [[P0:%.*]] = getelementptr i8, ptr %p, i64 [[I8]]
; CHECK:         [[E0:%.*]] = load double, ptr [[P0]], align 8
; CHECK:         [[V0:%.*]] = insertelement <2 x double> poison, double [[E0]], i64 0
; CHECK:         [[P1:%.*]] = getelementptr i8, ptr %p, i64 [[O1]]
; CHECK:         [[E1:%.*]] = load double, ptr [[P1]], align 8
; CHECK:         [[V1:%.*]] = insertelement <2 x double> [[V0]], double [[E1]], i64 1
; CHECK:         %w = fmul <2 x double> [[V1]], splat (double 2.000000e+00)
; CHECK:         [[W0:%.*]] = extractelement <2 x double> %w, i64 0
; CHECK:         [[P2:%.*]] = getelementptr i8, ptr %p, i64 [[O2]]
; CHECK:         store double [[W0]], ptr [[P2]], align 8
; CHECK:         [[W1:%.*]] = extractelement <2 x double> %w, i64 1
; CHECK:         [[P3:%.*]] = getelementptr i8, ptr %p, i64 [[O3]]
; CHECK:         store double [[W1]], ptr [[P3]], align 8
entry:
  %p = call noalias ptr @malloc(i64 3200)
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i4 = shl nuw nsw i64 %i, 2
  %q = getelementptr inbounds double, ptr %p, i64 %i4
  %v = load <2 x double>, ptr %q, align 8
  %w = fmul <2 x double> %v, splat (double 2.000000e+00)
  %i42 = or disjoint i64 %i4, 2
  %r = getelementptr inbounds double, ptr %p, i64 %i42
  store <2 x double> %w, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret ptr null
}
