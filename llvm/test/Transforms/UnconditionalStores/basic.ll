; RUN: opt < %s -S -passes=unconditional-stores | FileCheck %s

; A store that a loop does under a condition, to memory that the iteration
; has loaded, is done always: what was loaded is stored back when the
; condition is false.  The body of the loop is one block.

define void @flip(ptr %p, i64 %n, i64 %mask, i64 %bit) {
; CHECK-LABEL: define void @flip(
; CHECK:       loop:
; CHECK:         %old = load i64, ptr %q
; CHECK:         %new = xor i64 %old, %bit
; CHECK-NEXT:    [[SEL:%.*]] = select i1 %set, i64 %new, i64 %old
; CHECK-NEXT:    store i64 [[SEL]], ptr %q
; CHECK-NEXT:    br label %next
; CHECK-NOT:   then:
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %next ]
  %q = getelementptr i64, ptr %p, i64 %i
  %old = load i64, ptr %q
  %and = and i64 %old, %mask
  %set = icmp eq i64 %and, %mask
  br i1 %set, label %then, label %next

then:
  %new = xor i64 %old, %bit
  store i64 %new, ptr %q
  br label %next

next:
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; The memory that is stored was not loaded: it may be memory that cannot be
; written, and the store stays under its condition.

define void @other(ptr %p, ptr %r, i64 %n) {
; CHECK-LABEL: define void @other(
; CHECK:         br i1 %set, label %then, label %next
; CHECK:       then:
; CHECK-NEXT:    store i64 1, ptr %s
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %next ]
  %q = getelementptr i64, ptr %p, i64 %i
  %s = getelementptr i64, ptr %r, i64 %i
  %old = load i64, ptr %q
  %set = icmp eq i64 %old, 0
  br i1 %set, label %then, label %next

then:
  store i64 1, ptr %s
  br label %next

next:
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Something between the load and the branch may write the memory: what was
; loaded may no longer be what is there.

declare void @unknown()

define void @clobbered(ptr %p, i64 %n) {
; CHECK-LABEL: define void @clobbered(
; CHECK:         br i1 %set, label %then, label %next
; CHECK:       then:
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %next ]
  %q = getelementptr i64, ptr %p, i64 %i
  %old = load i64, ptr %q
  call void @unknown()
  %set = icmp eq i64 %old, 0
  br i1 %set, label %then, label %next

then:
  store i64 1, ptr %q
  br label %next

next:
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; Not in a loop: left alone.

define void @once(ptr %q) {
; CHECK-LABEL: define void @once(
; CHECK:         br i1 %set, label %then, label %next
entry:
  %old = load i64, ptr %q
  %set = icmp eq i64 %old, 0
  br i1 %set, label %then, label %next

then:
  store i64 1, ptr %q
  br label %next

next:
  ret void
}
