; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 | FileCheck %s
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-use-trip-histogram=false | FileCheck %s --check-prefix=OFF
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-min-trip=16 | FileCheck %s --check-prefix=OPTION

; A loop that is unrolled at run time and has a histogram of its trip counts
; from a profile (the loop metadata llvm.loop.trip_histogram: how often it
; ran 0, 1, ... 31 iterations, 32 to 63, and 64 or more) is unrolled as the
; histogram suggests, unless that is turned off or the options for it are
; given, which then decide for every loop.

; Short trips of every length from 1 to 31, equally often: the unrolled copy
; would add a second branch to mispredict.  It gets a least trip count of
; 32, and the remainder loop runs the short trips.

; CHECK-LABEL: define i64 @varying(
; CHECK:         icmp ult i64 %{{.*}}, 31
; CHECK:         %epil.trip = phi i64
; OFF-LABEL:   define i64 @varying(
; OFF:           icmp ult i64 %{{.*}}, 7
; OFF-NOT:       %epil.trip
; OPTION-LABEL: define i64 @varying(
; OPTION:        icmp ult i64 %{{.*}}, 15

define i64 @varying(ptr %p, i64 %n, i64 %h) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inc, %n
  br i1 %c, label %exit, label %for.body, !llvm.loop !0

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}

; Twenty iterations nearly every time: nothing is mispredicted, and the
; remainder is split by the bits of its trip count, four, two and one
; iterations with no test between them.

; CHECK-LABEL: define i64 @fixed(
; CHECK:         icmp ult i64 %{{.*}}, 7
; CHECK-NOT:     %epil.trip
; CHECK:       for.body.epil:
; CHECK-NOT:     br i1
; CHECK:         %mul.epil.3 = mul i64
; CHECK:       for.body.epil.epil:
; CHECK:         %mul.epil.epil.1 = mul i64
; OFF-LABEL:   define i64 @fixed(
; OFF:         for.body.epil:
; OFF:           br i1 %{{.*}}, label %for.body.epil, label
; OPTION-LABEL: define i64 @fixed(
; OPTION:        icmp ult i64 %{{.*}}, 15
; OPTION:        br i1 %{{.*}}, label %for.body.epil, label

define i64 @fixed(ptr %p, i64 %n, i64 %h) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inc, %n
  br i1 %c, label %exit, label %for.body, !llvm.loop !2

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}

; Mostly long: left as it is.

; CHECK-LABEL: define i64 @long(
; CHECK:         icmp ult i64 %{{.*}}, 7
; CHECK-NOT:     %epil.trip
; CHECK:       for.body.epil:
; CHECK:         br i1 %{{.*}}, label %for.body.epil, label

define i64 @long(ptr %p, i64 %n, i64 %h) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inc, %n
  br i1 %c, label %exit, label %for.body, !llvm.loop !4

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}

; No histogram: left as it is.

; CHECK-LABEL: define i64 @none(
; CHECK:         icmp ult i64 %{{.*}}, 7
; CHECK:       for.body.epil:
; CHECK:         br i1 %{{.*}}, label %for.body.epil, label

define i64 @none(ptr %p, i64 %n, i64 %h) {
entry:
  %cmp = icmp sgt i64 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i64 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %inc, %n
  br i1 %c, label %exit, label %for.body, !llvm.loop !6

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.trip_histogram", i64 0, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 100, i64 0, i64 0}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.trip_histogram", i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 200, i64 9500, i64 300, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0}
!4 = distinct !{!4, !5}
!5 = !{!"llvm.loop.trip_histogram", i64 0, i64 0, i64 0, i64 50, i64 0, i64 0, i64 0, i64 0, i64 0, i64 50, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 0, i64 100, i64 5000}
!6 = distinct !{!6}
