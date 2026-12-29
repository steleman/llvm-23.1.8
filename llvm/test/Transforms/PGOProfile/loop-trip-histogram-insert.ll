; RUN: opt < %s -S -passes=loop-trip-profile-insert | FileCheck %s
; RUN: opt < %s -S -passes='loop-trip-profile-insert,loop-trip-profile-collect' | FileCheck %s --check-prefix=GONE
; RUN: opt < %s -S -passes='default<O2>' -pgo-kind=pgo-instr-gen-pipeline -profile-file=%t.profraw | FileCheck %s --check-prefix=PLAIN
; RUN: opt < %s -S -passes='default<O2>' -pgo-kind=pgo-instr-gen-pipeline -profile-file=%t.profraw -pgo-loop-trip-histogram | FileCheck %s --check-prefix=PIPELINE

; For a histogram of the trip counts of a loop out of the edge counters of
; an instrumentation profile: the iterations are counted, and on the way out
; of the loop there is a switch on the count with an empty block for each
; of 0 to 31, one for 32 to 63, and one, where everything else goes, for 64
; and above.  The instrumentation that follows counts each of those edges.

; The loop leaves from its header, before the latch has run again: the count
; is the number of times the body ran.

; CHECK-LABEL: define i64 @while(
; CHECK:       header:
; CHECK-NEXT:    %tc = phi i64 [ %tc.next, %body ], [ 0, %entry ]
; CHECK:         br i1 %c, label %body, label %tc.exit
; CHECK:       body:
; CHECK:         %tc.next = add i64 %tc, 1
; CHECK-NEXT:    br label %header
; CHECK:       tc.exit:
; CHECK-NEXT:    [[UNDER64:%.*]] = icmp ult i64 %tc, 64
; CHECK-NEXT:    [[RANGE:%.*]] = select i1 [[UNDER64]], i64 32, i64 33
; CHECK-NEXT:    [[UNDER32:%.*]] = icmp ult i64 %tc, 32
; CHECK-NEXT:    %tc.bucket = select i1 [[UNDER32]], i64 %tc, i64 [[RANGE]]
; CHECK-NEXT:    switch i64 %tc.bucket, label %tc.over [
; CHECK-NEXT:      i64 0, label %tc.0
; CHECK-NEXT:      i64 1, label %tc.1
; CHECK:           i64 31, label %tc.31
; CHECK-NEXT:      i64 32, label %tc.32
; CHECK-NEXT:    ], !loop.trip.ladder
; CHECK:       tc.over:
; CHECK-NEXT:    br label %tc.join
; CHECK:       tc.0:
; CHECK-NEXT:    br label %tc.join
; CHECK:       tc.join:
; CHECK-NEXT:    br label %exit

; Taken out again, nothing of it is left but two empty blocks.

; GONE-LABEL:  define i64 @while(
; GONE-NOT:      %tc =
; GONE-NOT:      switch
; GONE:        tc.exit:
; GONE-NEXT:     br label %tc.join

; In the pipeline of a build that makes a profile it goes in before the
; edges are instrumented, if it is asked for: the function then has
; counters for the buckets and for the two selects that sort a count into
; them.

; PLAIN:       @__profc_while = {{.*}}global [2 x i64] zeroinitializer
; PIPELINE:    @__profc_while = {{.*}}global [37 x i64] zeroinitializer

define i64 @while(ptr %p, i64 %n, i64 %h) {
entry:
  br label %header
header:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %acc = phi i64 [ %h, %entry ], [ %mul, %body ]
  %c = icmp slt i64 %i, %n
  br i1 %c, label %body, label %exit
body:
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  %v = load i8, ptr %gep, align 1
  %z = zext i8 %v to i64
  %x = xor i64 %acc, %z
  %mul = mul i64 %x, 1099511628211
  %inc = add nuw nsw i64 %i, 1
  br label %header
exit:
  ret i64 %acc
}

; A loop that leaves from its latch has run it once more by then.

; CHECK-LABEL: define i64 @dowhile(
; CHECK:       body:
; CHECK-NEXT:    %tc = phi i64 [ %tc.next, %body ], [ 0, %entry ]
; CHECK:         %tc.next = add i64 %tc, 1
; CHECK-NEXT:    br i1 %c, label %body, label %tc.exit
; CHECK:       tc.exit:
; CHECK-NEXT:    icmp ult i64 %tc.next, 64

define i64 @dowhile(ptr %p, i64 %n) {
entry:
  br label %body
body:
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %i
  store i8 0, ptr %gep, align 1
  %inc = add nuw nsw i64 %i, 1
  %c = icmp slt i64 %inc, %n
  br i1 %c, label %body, label %exit
exit:
  ret i64 %inc
}

; Not counted: a loop that has another loop inside.  The inner one is.

; CHECK-LABEL: define void @nest(
; CHECK:       outer:
; CHECK-NEXT:    %i = phi
; CHECK:       inner:
; CHECK-NEXT:    %tc = phi i64

define void @nest(ptr %p, i64 %n) {
entry:
  br label %outer
outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  br label %inner
inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %gep = getelementptr inbounds i8, ptr %p, i64 %j
  store i8 0, ptr %gep, align 1
  %j.next = add nuw nsw i64 %j, 1
  %cj = icmp slt i64 %j.next, %i
  br i1 %cj, label %inner, label %outer.latch
outer.latch:
  %i.next = add nuw nsw i64 %i, 1
  %ci = icmp slt i64 %i.next, %n
  br i1 %ci, label %outer, label %exit
exit:
  ret void
}
