#include <freetoken/launch.h>
#include <freetoken/tensor.h>
#include <freetoken/utils.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/function.h>

namespace {

using namespace host;
using tvm::ffi::TensorView;
using Pack = Kernel<void(const void *, void *, void *, void *)>;

void check_bf16(TensorView t) {
  const auto dt = t.dtype();
  RuntimeCheck(dt.code == kDLBfloat && dt.bits == 16 && dt.lanes == 1);
}

tvm::ffi::Function pack_head_rows_bind(int64_t handle, int64_t n, int64_t k) {
  return tvm::ffi::Function::FromTyped([=, kernel = Pack{handle}](
      TensorView x, TensorView rows, TensorView extra, TensorView used) {
    auto d = SymbolicDevice{};
    check_bf16(x);
    TensorMatcher({1, n, k}).with_device<kDLCUDA>(d).verify(x);
    TensorMatcher({1, n * k / 256 * 97}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(rows);
    TensorMatcher({n * k / 8}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(extra);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(used);
    LaunchKernel(n * k / 1024, 128, d.unwrap())(
        kernel, x.data_ptr(), rows.data_ptr(), extra.data_ptr(), used.data_ptr());
  });
}

tvm::ffi::Function row_logits_bind(int64_t handle, int64_t n, int64_t k) {
  using Logits = Kernel<void(const void *, const void *, const void *, void *)>;
  return tvm::ffi::Function::FromTyped([=, kernel = Logits{handle}](
      TensorView rows, TensorView extra, TensorView x, TensorView out) {
    auto d = SymbolicDevice{};
    check_bf16(x);
    check_bf16(out);
    TensorMatcher({1, k}).with_device<kDLCUDA>(d).verify(x);
    TensorMatcher({1, n}).with_device<kDLCUDA>(d).verify(out);
    TensorMatcher({1, n * k / 256 * 97}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(rows);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device<kDLCUDA>(d).verify(extra);
    LaunchKernel(n / 32, 128, d.unwrap())(
        kernel, rows.data_ptr(), extra.data_ptr(), x.data_ptr(), out.data_ptr());
  });
}

} // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(pack_head_rows_bind, pack_head_rows_bind);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(row_logits_bind, row_logits_bind);
