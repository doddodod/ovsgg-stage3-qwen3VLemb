"""
物体对过滤模块：基于IoU和归一化中心距离的组合过滤

过滤逻辑：
- 条件A：IoU > 0（直接重叠）
- 条件B：归一化中心距离 < 阈值（Center_Distance / Image_Diagonal < Threshold）

一个物体对被保留，必须满足以上任意一个条件。
"""

import math
from typing import List, Dict, Tuple, Optional


def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    计算两个边界框的IoU（Intersection over Union）
    
    Args:
        bbox1: [x1, y1, x2, y2] 格式的边界框
        bbox2: [x1, y1, x2, y2] 格式的边界框
    
    Returns:
        IoU值，范围[0, 1]
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # 确保坐标顺序正确
    x1_1, x2_1 = min(x1_1, x2_1), max(x1_1, x2_1)
    y1_1, y2_1 = min(y1_1, y2_1), max(y1_1, y2_1)
    x1_2, x2_2 = min(x1_2, x2_2), max(x1_2, x2_2)
    y1_2, y2_2 = min(y1_2, y2_2), max(y1_2, y2_2)
    
    # 计算交集区域
    inter_x1 = max(x1_1, x1_2)
    inter_y1 = max(y1_1, y1_2)
    inter_x2 = min(x2_1, x2_2)
    inter_y2 = min(y2_1, y2_2)
    
    # 如果没有交集，返回0
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    
    # 计算交集面积
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # 计算并集面积
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - inter_area
    
    # 避免除零
    if union_area == 0:
        return 0.0
    
    iou = inter_area / union_area
    return iou


def calculate_center_distance(bbox1: List[float], bbox2: List[float]) -> float:
    """
    计算两个边界框中心点之间的欧氏距离
    
    Args:
        bbox1: [x1, y1, x2, y2] 格式的边界框
        bbox2: [x1, y1, x2, y2] 格式的边界框
    
    Returns:
        中心点之间的欧氏距离
    """
    x1_1, y1_1, x2_1, y2_1 = bbox1
    x1_2, y1_2, x2_2, y2_2 = bbox2
    
    # 确保坐标顺序正确
    x1_1, x2_1 = min(x1_1, x2_1), max(x1_1, x2_1)
    y1_1, y2_1 = min(y1_1, y2_1), max(y1_1, y2_1)
    x1_2, x2_2 = min(x1_2, x2_2), max(x1_2, x2_2)
    y1_2, y2_2 = min(y1_2, y2_2), max(y1_2, y2_2)
    
    # 计算中心点
    center1_x = (x1_1 + x2_1) / 2.0
    center1_y = (y1_1 + y2_1) / 2.0
    center2_x = (x1_2 + x2_2) / 2.0
    center2_y = (y1_2 + y2_2) / 2.0
    
    # 计算欧氏距离
    distance = math.sqrt((center1_x - center2_x) ** 2 + (center1_y - center2_y) ** 2)
    return distance


def calculate_image_diagonal(width: float, height: float) -> float:
    """
    计算图像对角线长度
    
    Args:
        width: 图像宽度
        height: 图像高度
    
    Returns:
        对角线长度
    """
    return math.sqrt(width ** 2 + height ** 2)


def calculate_normalized_distance(bbox1: List[float], bbox2: List[float], 
                                  image_width: float, image_height: float) -> float:
    """
    计算归一化的中心距离（相对于图像对角线）
    
    Args:
        bbox1: [x1, y1, x2, y2] 格式的边界框
        bbox2: [x1, y1, x2, y2] 格式的边界框
        image_width: 图像宽度
        image_height: 图像高度
    
    Returns:
        归一化距离，范围[0, +∞)，通常小于1
    """
    center_distance = calculate_center_distance(bbox1, bbox2)
    image_diagonal = calculate_image_diagonal(image_width, image_height)
    
    if image_diagonal == 0:
        return float('inf')
    
    normalized_distance = center_distance / image_diagonal
    return normalized_distance


def should_keep_pair(bbox1: List[float], bbox2: List[float], 
                     image_width: float, image_height: float,
                     distance_threshold: float = 0.3) -> Tuple[bool, Dict]:
    """
    判断一个物体对是否应该被保留
    
    保留条件（满足任意一个）：
    - 条件A：IoU > 0（直接重叠）
    - 条件B：归一化中心距离 < 阈值
    
    Args:
        bbox1: 第一个物体的边界框 [x1, y1, x2, y2]
        bbox2: 第二个物体的边界框 [x1, y1, x2, y2]
        image_width: 图像宽度
        image_height: 图像高度
        distance_threshold: 归一化距离阈值（默认0.3）
    
    Returns:
        (should_keep, info_dict):
        - should_keep: 是否保留该物体对
        - info_dict: 包含IoU、归一化距离等信息的字典
    """
    # 计算IoU
    iou = calculate_iou(bbox1, bbox2)
    
    # 计算归一化距离
    normalized_dist = calculate_normalized_distance(bbox1, bbox2, image_width, image_height)
    
    # 判断是否满足条件A（IoU > 0）
    condition_a = iou > 0
    
    # 判断是否满足条件B（归一化距离 < 阈值）
    condition_b = normalized_dist < distance_threshold
    
    # 满足任意一个条件即可保留
    should_keep = condition_a or condition_b
    
    info = {
        'iou': iou,
        'normalized_distance': normalized_dist,
        'center_distance': calculate_center_distance(bbox1, bbox2),
        'condition_a_met': condition_a,
        'condition_b_met': condition_b,
        'should_keep': should_keep
    }
    
    return should_keep, info


def filter_object_pairs(objects: List[Dict], image_width: float, image_height: float,
                       distance_threshold: float = 0.3) -> Tuple[List[Tuple[int, int]], Dict]:
    """
    过滤物体对，只保留满足条件的物体对
    
    Args:
        objects: 物体列表，每个物体包含'bbox'字段（[x1, y1, x2, y2]格式）
        image_width: 图像宽度
        image_height: 图像高度
        distance_threshold: 归一化距离阈值（默认0.3）
    
    Returns:
        (filtered_pairs, statistics):
        - filtered_pairs: 保留的物体对列表，每个元素为(object_idx1, object_idx2)
        - statistics: 统计信息字典
    """
    filtered_pairs = []
    all_pairs_info = []
    
    total_pairs = 0
    kept_pairs = 0
    pairs_by_condition_a = 0  # 仅通过条件A保留的
    pairs_by_condition_b = 0  # 仅通过条件B保留的
    pairs_by_both = 0  # 同时满足两个条件的
    
    # 遍历所有物体对
    for i in range(len(objects)):
        for j in range(len(objects)):
            if i == j:
                continue  # 跳过自己与自己的配对
            
            total_pairs += 1
            bbox1 = objects[i]['bbox']
            bbox2 = objects[j]['bbox']
            
            should_keep, info = should_keep_pair(
                bbox1, bbox2, image_width, image_height, distance_threshold
            )
            
            # 记录信息
            pair_info = {
                'object_idx1': i,
                'object_idx2': j,
                'object_id1': objects[i].get('id', i),
                'object_id2': objects[j].get('id', j),
                **info
            }
            all_pairs_info.append(pair_info)
            
            if should_keep:
                kept_pairs += 1
                filtered_pairs.append((i, j))
                
                # 统计满足的条件
                if info['condition_a_met'] and info['condition_b_met']:
                    pairs_by_both += 1
                elif info['condition_a_met']:
                    pairs_by_condition_a += 1
                elif info['condition_b_met']:
                    pairs_by_condition_b += 1
    
    statistics = {
        'total_pairs': total_pairs,
        'kept_pairs': kept_pairs,
        'filtered_pairs': total_pairs - kept_pairs,
        'keep_ratio': kept_pairs / total_pairs if total_pairs > 0 else 0.0,
        'pairs_by_condition_a_only': pairs_by_condition_a,
        'pairs_by_condition_b_only': pairs_by_condition_b,
        'pairs_by_both_conditions': pairs_by_both,
        'distance_threshold': distance_threshold,
        'all_pairs_info': all_pairs_info
    }
    
    return filtered_pairs, statistics


def calculate_gt_pair_recall(filtered_pairs: List[Tuple[int, int]], 
                             gt_relations: List[Dict],
                             objects: List[Dict]) -> Dict:
    """
    计算有GT的物体对的召回率
    
    Args:
        filtered_pairs: 过滤后保留的物体对列表，每个元素为(object_idx1, object_idx2)
        gt_relations: GT关系列表，每个关系包含'subject_id'和'object_id'
        objects: 物体列表，用于建立ID到索引的映射
    
    Returns:
        统计信息字典，包含召回率等指标
    """
    # 建立物体ID到索引的映射
    id_to_idx = {obj.get('id', idx): idx for idx, obj in enumerate(objects)}
    
    # 建立物体对索引集合（用于快速查找）
    filtered_pairs_set = set(filtered_pairs)
    
    # 收集所有GT物体对（使用索引）
    gt_pairs_set = set()
    gt_pairs_with_info = []
    
    for relation in gt_relations:
        subject_id = relation.get('subject_id')
        object_id = relation.get('object_id')
        
        if subject_id in id_to_idx and object_id in id_to_idx:
            subject_idx = id_to_idx[subject_id]
            object_idx = id_to_idx[object_id]
            gt_pairs_set.add((subject_idx, object_idx))
            gt_pairs_with_info.append({
                'subject_id': subject_id,
                'object_id': object_id,
                'subject_idx': subject_idx,
                'object_idx': object_idx,
                'predicate': relation.get('predicate', 'unknown')
            })
    
    # 统计被保留的GT物体对（按唯一物体对统计，不考虑一个物体对的多个关系）
    recalled_gt_pairs_set = set()  # 使用set来去重，只统计唯一的物体对
    recalled_gt_pairs_info = []  # 保留详细信息（用于调试）
    
    for relation in gt_relations:
        subject_id = relation.get('subject_id')
        object_id = relation.get('object_id')
        
        if subject_id in id_to_idx and object_id in id_to_idx:
            subject_idx = id_to_idx[subject_id]
            object_idx = id_to_idx[object_id]
            pair = (subject_idx, object_idx)
            
            # 如果这个物体对被过滤保留了，添加到召回集合中
            if pair in filtered_pairs_set:
                if pair not in recalled_gt_pairs_set:
                    recalled_gt_pairs_set.add(pair)
                    recalled_gt_pairs_info.append({
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'subject_idx': subject_idx,
                        'object_idx': object_idx,
                        'predicate': relation.get('predicate', 'unknown')
                    })
    
    # 统计未召回的GT物体对（按唯一物体对统计）
    missed_gt_pairs_set = gt_pairs_set - recalled_gt_pairs_set
    missed_gt_pairs_info = []
    for relation in gt_relations:
        subject_id = relation.get('subject_id')
        object_id = relation.get('object_id')
        
        if subject_id in id_to_idx and object_id in id_to_idx:
            subject_idx = id_to_idx[subject_id]
            object_idx = id_to_idx[object_id]
            pair = (subject_idx, object_idx)
            
            if pair in missed_gt_pairs_set:
                # 只添加一次（避免重复）
                if not any(m['subject_idx'] == subject_idx and m['object_idx'] == object_idx 
                          for m in missed_gt_pairs_info):
                    missed_gt_pairs_info.append({
                        'subject_id': subject_id,
                        'object_id': object_id,
                        'subject_idx': subject_idx,
                        'object_idx': object_idx,
                        'predicate': relation.get('predicate', 'unknown')
                    })
    
    total_gt_pairs = len(gt_pairs_set)  # 唯一的GT物体对数量
    recalled_count = len(recalled_gt_pairs_set)  # 被召回的唯一GT物体对数量
    missed_count = len(missed_gt_pairs_set)  # 未召回的唯一GT物体对数量
    recall = recalled_count / total_gt_pairs if total_gt_pairs > 0 else 0.0
    
    return {
        'total_gt_pairs': total_gt_pairs,
        'recalled_gt_pairs': recalled_count,
        'missed_gt_pairs': missed_count,
        'recall': recall,
        'recalled_pairs_info': recalled_gt_pairs_info,
        'missed_pairs_info': missed_gt_pairs_info
    }


def filter_and_evaluate(image_data: Dict, distance_threshold: float = 0.3) -> Dict:
    """
    对单张图片进行物体对过滤和GT召回率评估
    
    Args:
        image_data: 图片数据字典，包含：
            - 'objects': 物体列表
            - 'relations': GT关系列表
            - 'image_width': 图像宽度（可选，如果不存在则从图像路径读取）
            - 'image_height': 图像高度（可选）
            - 'image_path': 图像路径（可选，用于读取尺寸）
        distance_threshold: 归一化距离阈值（默认0.3）
    
    Returns:
        包含过滤结果和评估结果的字典
    """
    from PIL import Image
    import os
    
    objects = image_data.get('objects', [])
    relations = image_data.get('relations', [])
    
    # 获取图像尺寸
    if 'image_width' in image_data and 'image_height' in image_data:
        image_width = image_data['image_width']
        image_height = image_data['image_height']
    elif 'image_path' in image_data:
        image_path = image_data['image_path']
        if os.path.exists(image_path):
            with Image.open(image_path) as img:
                image_width, image_height = img.size
        else:
            raise ValueError(f"图像文件不存在: {image_path}")
    else:
        raise ValueError("无法获取图像尺寸：需要提供'image_width'和'image_height'或'image_path'")
    
    # 过滤物体对
    filtered_pairs, filter_stats = filter_object_pairs(
        objects, image_width, image_height, distance_threshold
    )
    
    # 计算GT召回率
    gt_recall_stats = calculate_gt_pair_recall(filtered_pairs, relations, objects)
    
    return {
        'image_id': image_data.get('image_id', 'unknown'),
        'image_width': image_width,
        'image_height': image_height,
        'image_diagonal': calculate_image_diagonal(image_width, image_height),
        'distance_threshold': distance_threshold,
        'filter_statistics': filter_stats,
        'gt_recall_statistics': gt_recall_stats,
        'filtered_pairs': filtered_pairs
    }


if __name__ == "__main__":
    # 测试代码
    import json
    
    # 示例数据
    test_objects = [
        {'id': 0, 'bbox': [10, 10, 50, 50], 'class_name': 'person'},
        {'id': 1, 'bbox': [45, 45, 85, 85], 'class_name': 'car'},
        {'id': 2, 'bbox': [200, 200, 250, 250], 'class_name': 'tree'},
    ]
    
    test_relations = [
        {'subject_id': 0, 'object_id': 1, 'predicate': 'near'},
        {'subject_id': 0, 'object_id': 2, 'predicate': 'looking at'},
    ]
    
    test_image_data = {
        'image_id': 'test_001',
        'objects': test_objects,
        'relations': test_relations,
        'image_width': 300,
        'image_height': 300
    }
    
    # 测试过滤和评估
    result = filter_and_evaluate(test_image_data, distance_threshold=0.3)
    
    print("=" * 80)
    print("物体对过滤和GT召回率评估结果")
    print("=" * 80)
    print(f"\n图像信息:")
    print(f"  图像ID: {result['image_id']}")
    print(f"  图像尺寸: {result['image_width']} x {result['image_height']}")
    print(f"  图像对角线: {result['image_diagonal']:.2f}")
    print(f"  距离阈值: {result['distance_threshold']}")
    
    print(f"\n过滤统计:")
    filter_stats = result['filter_statistics']
    print(f"  总物体对数: {filter_stats['total_pairs']}")
    print(f"  保留物体对数: {filter_stats['kept_pairs']}")
    print(f"  过滤物体对数: {filter_stats['filtered_pairs']}")
    print(f"  保留率: {filter_stats['keep_ratio']:.2%}")
    print(f"  仅通过条件A（IoU>0）: {filter_stats['pairs_by_condition_a_only']}")
    print(f"  仅通过条件B（距离<阈值）: {filter_stats['pairs_by_condition_b_only']}")
    print(f"  同时满足两个条件: {filter_stats['pairs_by_both_conditions']}")
    
    print(f"\nGT召回率统计:")
    gt_stats = result['gt_recall_statistics']
    print(f"  总GT物体对数: {gt_stats['total_gt_pairs']}")
    print(f"  召回GT物体对数: {gt_stats['recalled_gt_pairs']}")
    print(f"  未召回GT物体对数: {gt_stats['missed_gt_pairs']}")
    print(f"  GT召回率: {gt_stats['recall']:.2%}")
    
    if gt_stats['missed_pairs_info']:
        print(f"\n未召回的GT物体对:")
        for missed in gt_stats['missed_pairs_info']:
            print(f"  - 物体{missed['subject_id']} -> 物体{missed['object_id']} ({missed['predicate']})")
    
    print("=" * 80)

