; With -inline-keep-callers-inlinable, a call is not inlined into a
; function if that would make the function too large to be inlined into
; two or more of its own callers: @routine stays small and is inlined into
; @row twice (where @large then follows it). Without the option
; @large is inlined into @routine first, which is then too large for @row.
;
; RUN: opt -passes='cgscc(inline)' -inline-threshold=60 -S %s \
; RUN:   | FileCheck %s --check-prefix=PLAIN
; RUN: opt -passes='cgscc(inline)' -inline-threshold=60 \
; RUN:   -inline-keep-callers-inlinable -S %s | FileCheck %s --check-prefix=KEEP

; PLAIN-LABEL: define void @row(
; PLAIN: call void @routine(
; PLAIN: call void @routine(

; KEEP-LABEL: define void @row(
; KEEP-NOT: call void @routine(
; KEEP: store i32 1, ptr %p
; KEEP-NOT: call void @routine(
; KEEP: store i32 2, ptr %q

@flag = external global i32
@a = external global [64 x i32]
define void @large(i32 %x) {
entry:
  %p0 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 0
  store volatile i32 %x, ptr %p0
  %p1 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 1
  store volatile i32 %x, ptr %p1
  %p2 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 2
  store volatile i32 %x, ptr %p2
  %p3 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 3
  store volatile i32 %x, ptr %p3
  %p4 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 4
  store volatile i32 %x, ptr %p4
  %p5 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 5
  store volatile i32 %x, ptr %p5
  %p6 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 6
  store volatile i32 %x, ptr %p6
  %p7 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 7
  store volatile i32 %x, ptr %p7
  %p8 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 8
  store volatile i32 %x, ptr %p8
  %p9 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 9
  store volatile i32 %x, ptr %p9
  %p10 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 10
  store volatile i32 %x, ptr %p10
  %p11 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 11
  store volatile i32 %x, ptr %p11
  %p12 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 12
  store volatile i32 %x, ptr %p12
  %p13 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 13
  store volatile i32 %x, ptr %p13
  %p14 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 14
  store volatile i32 %x, ptr %p14
  %p15 = getelementptr inbounds [64 x i32], ptr @a, i64 0, i64 15
  store volatile i32 %x, ptr %p15
  ret void
}

define internal void @routine(ptr %p, i32 %x) {
entry:
  %f = load i32, ptr @flag
  %set = icmp ne i32 %f, 0
  br i1 %set, label %slow, label %fast

slow:
  call void @large(i32 %x)
  ret void

fast:
  store i32 %x, ptr %p
  ret void
}

define void @other(i32 %x) {
entry:
  call void @large(i32 %x)
  ret void
}

define void @row(ptr %p, ptr %q) {
entry:
  call void @routine(ptr %p, i32 1)
  call void @routine(ptr %q, i32 2)
  ret void
}
