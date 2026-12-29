; RUN: opt < %s -S -passes=flag-versioning | FileCheck %s

; A function with two loops, a test of a flag before each and a call that is
; only made when the flag is set, gets a version for the flag being unset:
; the version has neither the tests nor the call, and is entered when the
; flag has the value it was initialized with.

@tracing = internal global i32 0
@counter = internal global i32 0

declare void @llvm.donothing()

define internal void @trace(i32 %what) {
  %c = load i32, ptr @counter
  %n = add i32 %c, %what
  store i32 %n, ptr @counter
  ret void
}

define void @twice(ptr %p, i64 %n) {
; CHECK-LABEL: define void @twice(
; CHECK:       flags.check:
; CHECK-NEXT:    [[F:%.*]] = load i32, ptr @tracing
; CHECK-NEXT:    [[UNSET:%.*]] = icmp eq i32 [[F]], 0
; CHECK-NEXT:    br i1 [[UNSET]], label %flags.unset, label %entry
; CHECK:       flags.unset:
; CHECK-NEXT:    tail call void @twice.unset(ptr %p, i64 %n)
; CHECK-NEXT:    ret void
; The function itself is as it was.
; CHECK:       entry:
; CHECK:         call void @trace(i32 1)
; CHECK:         call void @trace(i32 2)
entry:
  %t1 = load i32, ptr @tracing
  %on1 = icmp ne i32 %t1, 0
  br i1 %on1, label %trace1, label %loop1

trace1:
  call void @trace(i32 1)
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ 0, %trace1 ], [ %i.next, %loop1 ]
  %q = getelementptr i32, ptr %p, i64 %i
  store i32 1, ptr %q
  %i.next = add i64 %i, 1
  %done1 = icmp eq i64 %i.next, %n
  br i1 %done1, label %between, label %loop1

between:
  %t2 = load i32, ptr @tracing
  %on2 = icmp ne i32 %t2, 0
  br i1 %on2, label %trace2, label %loop2

trace2:
  call void @trace(i32 2)
  br label %loop2

loop2:
  %j = phi i64 [ 0, %between ], [ 0, %trace2 ], [ %j.next, %loop2 ]
  %r = getelementptr i32, ptr %p, i64 %j
  %v = load i32, ptr %r
  %w = add i32 %v, 1
  store i32 %w, ptr %r
  %j.next = add i64 %j, 1
  %done2 = icmp eq i64 %j.next, %n
  br i1 %done2, label %exit, label %loop2

exit:
  ret void
}

; A function that sets the flag between its loops: a version in which the
; flag is taken to stay unset would be wrong, and none is made.

define void @sets(ptr %p, i64 %n) {
; CHECK-LABEL: define void @sets(
; CHECK-NEXT:  entry:
; CHECK-NOT:     flags.check
entry:
  %t1 = load i32, ptr @tracing
  %on1 = icmp ne i32 %t1, 0
  br i1 %on1, label %trace1, label %loop1

trace1:
  call void @trace(i32 1)
  br label %loop1

loop1:
  %i = phi i64 [ 0, %entry ], [ 0, %trace1 ], [ %i.next, %loop1 ]
  %q = getelementptr i32, ptr %p, i64 %i
  store i32 1, ptr %q
  %i.next = add i64 %i, 1
  %done1 = icmp eq i64 %i.next, %n
  br i1 %done1, label %between, label %loop1

between:
  store i32 1, ptr @tracing
  br label %loop2

loop2:
  %j = phi i64 [ 0, %between ], [ %j.next, %loop2 ]
  %r = getelementptr i32, ptr %p, i64 %j
  store i32 2, ptr %r
  %j.next = add i64 %j, 1
  %done2 = icmp eq i64 %j.next, %n
  br i1 %done2, label %exit, label %loop2

exit:
  ret void
}

; The version: two loops with nothing between them but a branch.

; CHECK-LABEL: define internal void @twice.unset(
; CHECK-NOT:     @tracing
; CHECK-NOT:     call void @trace
; CHECK:       loop1:
; CHECK:         br i1 %done1, label %between, label %loop1
; CHECK:       between:
; CHECK-NEXT:    br label %loop2
; CHECK:       loop2:
; CHECK:         ret void
