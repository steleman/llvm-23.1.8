; RUN: opt < %s -S -passes=array-remapping | FileCheck %s

; An array of 100 records of three doubles, with a margin of ten records in
; front that the pointer is moved over, kept in a variable with internal
; linkage, and walked by a function of the program.  Element E of record C
; goes from 8 * (3 * C + E) bytes to 8 * (100 * E + C) bytes from the start.

declare noalias ptr @malloc(i64)
declare void @free(ptr)

@grid = internal global ptr null

; The pointer that was 240 bytes, ten records, into the allocation is ten
; elements into it.

define i32 @main() {
; CHECK-LABEL: define i32 @main(
; CHECK:         %p = call noalias ptr @malloc(i64 2400)
; CHECK:         [[MOVED:%.*]] = getelementptr i8, ptr %p, i64 80
; CHECK-NEXT:    store ptr [[MOVED]], ptr @grid
; CHECK:         %g = load ptr, ptr @grid
; CHECK-NEXT:    call void @sweep(ptr %g, i64 80)
; CHECK:         [[START:%.*]] = getelementptr i8, ptr %g2, i64 -80
; CHECK-NEXT:    call void @free(ptr [[START]])
entry:
  %p = call noalias ptr @malloc(i64 2400)
  %q = getelementptr inbounds i8, ptr %p, i64 240
  store ptr %q, ptr @grid
  %g = load ptr, ptr @grid
  call void @sweep(ptr %g, i64 80)
  %g2 = load ptr, ptr @grid
  %start = getelementptr inbounds i8, ptr %g2, i64 -240
  call void @free(ptr %start)
  ret i32 0
}

; g[3 * i] = g[3 * i + 1] + g[3 * (i - 1) + 2]: three arrays, each walked an
; element at a time.  The third element of the record before is at
; 8 * (200 + i - 1).  The parameter was promised to be aligned to 16 bytes
; and the store to it as well: an element is aligned as an element is.

define internal void @sweep(ptr align 16 %g, i64 %n) {
; CHECK-LABEL: define internal void @sweep(
; CHECK-SAME:    ptr %g, i64 %n)
; CHECK:       loop:
; CHECK:         [[I8:%.*]] = shl {{.*}}i64 %i, 3
; CHECK:         [[O1:%.*]] = add {{.*}}i64 [[I8]], 800
; CHECK:         [[O2:%.*]] = add {{.*}}i64 [[I8]], 1592
; CHECK:         [[P1:%.*]] = getelementptr i8, ptr %g, i64 [[O1]]
; CHECK:         %a = load double, ptr [[P1]], align 8
; CHECK:         [[P2:%.*]] = getelementptr i8, ptr %g, i64 [[O2]]
; CHECK:         %b = load double, ptr [[P2]], align 8
; CHECK:         [[P0:%.*]] = getelementptr i8, ptr %g, i64 [[I8]]
; CHECK:         store double %s, ptr [[P0]], align 8
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %base = mul nuw nsw i64 %i, 3
  %i1 = add nuw nsw i64 %base, 1
  %p1 = getelementptr inbounds double, ptr %g, i64 %i1
  %a = load double, ptr %p1, align 8
  %i2 = add nsw i64 %base, -1
  %p2 = getelementptr inbounds double, ptr %g, i64 %i2
  %b = load double, ptr %p2, align 8
  %s = fadd double %a, %b
  %p0 = getelementptr inbounds double, ptr %g, i64 %base
  store double %s, ptr %p0, align 16
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}
