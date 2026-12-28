; RUN: opt < %s -S -passes=array-remapping | FileCheck %s

; Arrays that are left as they are, each for a reason.  Every function has
; the loop of the first one, which walks records of two doubles.

declare noalias ptr @malloc(i64)
declare void @use(ptr)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

@visible = global ptr null
@table = internal global [2 x ptr] zeroinitializer

; CHECK-LABEL: define void @escapes(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i21
; The pointer goes to a function that is not part of the program.
define void @escapes(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  call void @use(ptr %p)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %q = getelementptr inbounds double, ptr %p, i64 %i21
  %v = load double, ptr %q, align 8
  %r = getelementptr inbounds double, ptr %p, i64 %i2
  store double %v, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @seen(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i21
; It is stored in a variable that other parts of a program can see.
define void @seen(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  store ptr %p, ptr @visible
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %q = getelementptr inbounds double, ptr %p, i64 %i21
  %v = load double, ptr %q, align 8
  %r = getelementptr inbounds double, ptr %p, i64 %i2
  store double %v, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @filled(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i21
; It is written by something that is not a store of an element.
define void @filled(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  call void @llvm.memset.p0.i64(ptr %p, i8 0, i64 1600, i1 false)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %q = getelementptr inbounds double, ptr %p, i64 %i21
  %v = load double, ptr %q, align 8
  %r = getelementptr inbounds double, ptr %p, i64 %i2
  store double %v, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @sized(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i21
; Its size is not known when the program is compiled.
define void @sized(i64 %n, i64 %bytes) {
entry:
  %p = call noalias ptr @malloc(i64 %bytes)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i21 = or disjoint i64 %i2, 1
  %q = getelementptr inbounds double, ptr %p, i64 %i21
  %v = load double, ptr %q, align 8
  %r = getelementptr inbounds double, ptr %p, i64 %i2
  store double %v, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @any(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %k
; An element is read at an index that is not a record and a constant.
define void @any(i64 %n, i64 %k) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  %x = getelementptr inbounds double, ptr %p, i64 %k
  %xv = load double, ptr %x, align 8
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %r = getelementptr inbounds double, ptr %p, i64 %i2
  store double %xv, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @plain(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i
; It is walked an element at a time: there are no records.
define void @plain(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %r = getelementptr inbounds double, ptr %p, i64 %i
  store double 1.000000e+00, ptr %r, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define void @wide(
; CHECK:         getelementptr inbounds double, ptr %p, i64 %i2
; CHECK-NEXT:    load i128, ptr %q, align 8
; Two elements are read as one value that is not a vector of them.
define void @wide(i64 %n) {
entry:
  %p = call noalias ptr @malloc(i64 1600)
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %i2 = shl nuw nsw i64 %i, 1
  %q = getelementptr inbounds double, ptr %p, i64 %i2
  %v = load i128, ptr %q, align 8
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
