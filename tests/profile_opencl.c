// Build as an alternative plugin to time each GPU kernel on the device clock.
// See FINAL_REPORT.md for the build and benchmark commands.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <stdio.h>

static cl_command_queue profile_queue(cl_context context, cl_device_id device,
                                      cl_command_queue_properties properties, cl_int *error) {
    return clCreateCommandQueue(context, device, properties | CL_QUEUE_PROFILING_ENABLE, error);
}

static cl_int profile_kernel(cl_command_queue queue, cl_kernel kernel, cl_uint dims,
                             const size_t *offset, const size_t *global, const size_t *local,
                             cl_uint num_wait, const cl_event *wait, cl_event *requested) {
    cl_event event;
    cl_int status = clEnqueueNDRangeKernel(queue, kernel, dims, offset, global, local,
                                           num_wait, wait, &event);
    if (status != CL_SUCCESS) return status;
    if (requested) *requested = event;
    cl_ulong start, end;
    char name[128];
    status = clWaitForEvents(1, &event);
    if (status == CL_SUCCESS)
        status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START, sizeof(start), &start, NULL);
    if (status == CL_SUCCESS)
        status = clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END, sizeof(end), &end, NULL);
    if (status == CL_SUCCESS)
        status = clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof(name), name, NULL);
    if (status == CL_SUCCESS)
        fprintf(stderr, "[opencl] %s %zu %zu %llu ns\n", name, global[0],
                dims > 1 ? global[1] : 1, (unsigned long long)(end - start));
    if (!requested) clReleaseEvent(event);
    return status;
}

static cl_mem profile_buffer(cl_context context, cl_mem_flags flags, size_t size,
                             void *host, cl_int *error) {
    cl_mem buffer = clCreateBuffer(context, flags, size, host, error);
    if (buffer && (flags & CL_MEM_COPY_HOST_PTR))
        fprintf(stderr, "[opencl-copy-in] %zu bytes\n", size);
    return buffer;
}

static cl_int profile_read(cl_command_queue queue, cl_mem buffer, cl_bool blocking,
                           size_t offset, size_t size, void *dst, cl_uint num_wait,
                           const cl_event *wait, cl_event *event) {
    cl_int status = clEnqueueReadBuffer(queue, buffer, blocking, offset, size, dst, num_wait, wait, event);
    if (status == CL_SUCCESS && blocking)
        fprintf(stderr, "[opencl-read] %zu bytes\n", size);
    return status;
}

#define clCreateBuffer profile_buffer
#define clEnqueueReadBuffer profile_read
#define clCreateCommandQueue profile_queue
#define clEnqueueNDRangeKernel profile_kernel
#include "../src/gpu/opencl.c"
