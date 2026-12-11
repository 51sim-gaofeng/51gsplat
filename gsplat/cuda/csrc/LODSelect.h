/*
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

namespace at
{
class Tensor;
}

namespace gsplat
{
void launch_lod_build_binary_children_kernel(
    const at::Tensor &parents,
    at::Tensor &children
);

void launch_lod_select_topdown_kernels(
    const at::Tensor &centers,
    const at::Tensor &sizes,
    const at::Tensor &radii,
    const at::Tensor &children,
    const at::Tensor &is_leaf,
    const at::Tensor &root_ids,
    const at::Tensor &cam_pos,
    const at::Tensor &w2c,
    const at::Tensor &K,
    int camera_model,
    float k1,
    float k2,
    float k3,
    float k4,
    int image_width,
    int image_height,
    float near_plane,
    float error_threshold_px,
    float near_full_dist,
    int max_depth,
    at::Tensor &proxy_ids,
    at::Tensor &leaf_ids,
    at::Tensor &counts
);

void launch_lod_select_active_topdown_kernels(
    const at::Tensor &centers,
    const at::Tensor &sizes,
    const at::Tensor &radii,
    const at::Tensor &children,
    const at::Tensor &is_leaf,
    const at::Tensor &leaf_starts,
    const at::Tensor &leaf_lengths,
    const at::Tensor &root_ids,
    const at::Tensor &cam_pos,
    const at::Tensor &w2c,
    const at::Tensor &K,
    int camera_model,
    float k1,
    float k2,
    float k3,
    float k4,
    int image_width,
    int image_height,
    float near_plane,
    float error_threshold_px,
    float near_full_dist,
    int max_depth,
    int exact_capacity,
    int proxy_pool_offset,
    at::Tensor &active_ids,
    at::Tensor &counts,
    at::Tensor &frontier_a,
    at::Tensor &frontier_b,
    at::Tensor &frustum_planes,
    float fisheye_max_theta = 0.0f
);

void launch_lod_map_active_resident_kernel(
    const at::Tensor &logical_ids,
    const at::Tensor &resident_slots,
    const at::Tensor &node_pages,
    int page_points,
    int exact_capacity,
    int proxy_pool_offset,
    at::Tensor &physical_ids,
    at::Tensor &counts
);
} // namespace gsplat
