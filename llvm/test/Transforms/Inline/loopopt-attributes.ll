; What "#pragma loopopt" says of the loops of a function goes with them into
; the function that they are inlined into.
;
; RUN: opt -passes='cgscc(inline)' -S %s | FileCheck %s

; CHECK: define void @caller() [[ATTRS:#[0-9]+]] {
; CHECK-NOT: call void @{{fuse|nofuse|stores}}
; CHECK: attributes [[ATTRS]] = { {{.*}}"loopopt-fuse" "loopopt-nofuse" "unconditional-stores" }

declare void @work()

define internal void @fuse() "loopopt-fuse" {
  call void @work()
  ret void
}

define internal void @nofuse() "loopopt-nofuse" {
  call void @work()
  ret void
}

define internal void @stores() "unconditional-stores" {
  call void @work()
  ret void
}

define void @caller() {
  call void @fuse()
  call void @nofuse()
  call void @stores()
  ret void
}
