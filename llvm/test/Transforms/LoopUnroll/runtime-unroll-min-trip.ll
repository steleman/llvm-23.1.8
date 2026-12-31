; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-min-trip=32 | FileCheck %s --check-prefixes=CHECK,MIN
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-min-trip=8 | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 | FileCheck %s --check-prefixes=CHECK,DEFAULT
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-min-trip=32 -unroll-runtime-epilog=false -unroll-remainder | FileCheck %s --check-prefixes=CHECK,MIN
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=8 -unroll-runtime-min-trip=300 | FileCheck %s --check-prefix=NARROW
; Unrolled by two the remainder is one iteration and no loop; with a least
; trip count it also runs every loop that is shorter than that, and has to
; stay a loop.
; RUN: opt < %s -S -passes=loop-unroll -unroll-runtime -unroll-count=2 -unroll-runtime-min-trip=32 | FileCheck %s --check-prefix=TWO
; TWO-LABEL: define i64 @hash(
; TWO: icmp ult i64 %{{.*}}, 31
; TWO: br i1 %{{.*}}, label %for.body.epil, label

; With -unroll-runtime-min-trip=N, N above the unroll count, the unrolled
; copy of a runtime unrolled loop runs only if the loop has at least N
; iterations.  A shorter loop is run by the remainder loop, all of it: its
; trip count is the whole trip count on that way in, and the remainder
; after the unrolled loop on the other.  The remainder is then behind the
; loop and stays a loop, whatever else is asked for, and nothing is assumed
; about its trip count, which can be a multiple of the unroll count.
; A value that is not above the unroll count changes nothing.

define i64 @hash(ptr %p, i64 %n, i64 %h) {
; CHECK-LABEL: define i64 @hash(
; CHECK:       for.body.preheader:
; CHECK:         %xtraiter = and i64 %n, 7
; MIN-NEXT:      [[SHORT:%.*]] = icmp ult i64 %{{.*}}, 31
; DEFAULT-NEXT:  [[SHORT:%.*]] = icmp ult i64 %{{.*}}, 7
; CHECK-NEXT:    br i1 [[SHORT]], label %for.body.epil.preheader, label %for.body.preheader.new
;
; CHECK:       for.body:
; CHECK:         %mul.7 = mul i64
; CHECK:         br i1 %{{.*}}, label %{{.*}}, label %for.body
;
; CHECK:       for.body.epil.preheader:
; MIN-NEXT:      %epil.trip = phi i64 [ %xtraiter, %{{.*}} ], [ %n, %for.body.preheader ]
; MIN-NOT:       call void @llvm.assume
; DEFAULT:       call void @llvm.assume
; CHECK:       for.body.epil:
; CHECK:         %mul.epil = mul i64
; MIN:           icmp ne i64 %epil.iter.next, %epil.trip
; DEFAULT:       icmp ne i64 %epil.iter.next, %xtraiter
; CHECK-NEXT:    br i1 %{{.*}}, label %for.body.epil, label %{{.*}}
; CHECK-NOT:     mul i64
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
  br i1 %c, label %exit, label %for.body

exit:
  %r = phi i64 [ %h, %entry ], [ %mul, %for.body ]
  ret i64 %r
}

; A trip count of eight bits cannot be compared with 300: no least trip
; count is used, and the unrolled loop runs from eight iterations on.

define i8 @narrow(ptr %p, i8 %n) {
; CHECK-LABEL: define i8 @narrow(
; MIN:           icmp ult i8 %{{.*}}, 31
; NARROW-LABEL: define i8 @narrow(
; NARROW:        icmp ult i8 %{{.*}}, 7
entry:
  %cmp = icmp ne i8 %n, 0
  br i1 %cmp, label %for.body, label %exit

for.body:
  %i = phi i8 [ 0, %entry ], [ %inc, %for.body ]
  %acc = phi i8 [ 1, %entry ], [ %mul, %for.body ]
  %gep = getelementptr inbounds i8, ptr %p, i8 %i
  %v = load i8, ptr %gep, align 1
  %x = xor i8 %acc, %v
  %mul = mul i8 %x, 31
  %inc = add nuw i8 %i, 1
  %c = icmp eq i8 %inc, %n
  br i1 %c, label %exit, label %for.body

exit:
  %r = phi i8 [ 1, %entry ], [ %mul, %for.body ]
  ret i8 %r
}
