import os

import numpy as np
from sklearn.cluster import DBSCAN
import open3d as o3d
from plyfile import PlyData

import ifcopenshell
import ifcopenshell.geom


def read_data(path):
    if not os.path.exists(pred_path):
            raise FileNotFoundError(f"The .ply file at {pred_path} does not exist")
        
    plydata = PlyData.read(pred_path)
    vertex_element = None
    for element in plydata.elements:
        if element.name == 'vertex':
            vertex_element = element
            break
    if vertex_element is None:
        raise ValueError(f"The .ply file at {pred_path} does not contain a 'vertex' element")
    
    vertex_data = plydata['vertex']
    points = np.vstack((vertex_data['x'], vertex_data['y'], vertex_data['z'])).T
    pred = vertex_data['P']

    return points, pred

def analyze_point_cloud_instances_with_oriented_bboxes(path, eps=0.07, min_samples=20,
                                                       analyze_stacking=True, vertical_tolerance=0.3,
                                                       horizontal_tolerance=1.5):
    try:
        points, pred = read_data(path)
    
        gp_mask = (pred == 4)
        gb_mask = (pred == 3)
        combined_mask = gp_mask | gb_mask
        
        cropped_points = points[combined_mask]
        cropped_pred = pred[combined_mask]
        
        # If no GB or GP points are found, return None for all values
        if cropped_points.shape[0] == 0:
            print("No points found for GP or GB classes - returning None")
            return None, None, None, None, None
        
        clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(cropped_points[:, :3])
        labels = clustering.labels_
        
        unique_labels = np.unique(labels)
        noise_points = np.sum(labels == -1)
        n_clusters = len(unique_labels) - (1 if -1 in labels else 0)
        
        gp_instance_count = 0
        gb_instance_count = 0
        cluster_info = {}
        geometries = []
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(cropped_points[:, :3])
        
        colors = np.zeros((cropped_points.shape[0], 3))
        color_map = {
            3: [1.0, 1.0, 0.0],    # Yellow GB
            4: [1.0, 0.0, 1.0],    # Magenta GP
            -1: [0.5, 0.5, 0.5]    # Gray for noise
        }
        
        for label in unique_labels:
            if label == -1:
                continue
                
            cluster_mask = (labels == label)
            cluster_points = cropped_points[cluster_mask]
            cluster_pred = cropped_pred[cluster_mask]
            
            gp_points = np.sum(cluster_pred == 4)
            gb_points = np.sum(cluster_pred == 3)
            
            if gp_points > gb_points:
                gp_instance_count += 1
                cluster_type = "GP"
                bbox_color = [1.0, 0.0, 1.0]
            else:
                gb_instance_count += 1
                cluster_type = "GB"
                bbox_color = [1.0, 1.0, 0.0]
            
            cluster_pcd = o3d.geometry.PointCloud()
            cluster_pcd.points = o3d.utility.Vector3dVector(cluster_points[:, :3])
            
            obb = cluster_pcd.get_oriented_bounding_box()
            obb.color = bbox_color
            
            center = obb.center
            extent = obb.extent
            R = obb.R
            
            geometries.append(obb)
            
            cluster_info[label] = {
                'type': cluster_type,
                'point_count': cluster_points.shape[0],
                'center': center,
                'extent': extent,
                'rotation': R,
                'points': cluster_points[:, :3]  # Store points for later use in grouping visualization
            }
        
        # Group stacked instances
        stacked_groups = {}
        if analyze_stacking and cluster_info:
            clusters = [(label, info) for label, info in cluster_info.items()]
            n_clusters = len(clusters)
            visited = [False] * n_clusters
            group_id = 0
            
            # Define group colors (cycling through distinct colors)
            group_colors = [
                [1.0, 0.0, 0.0],  # Red
                [0.0, 1.0, 0.0],  # Green
                [0.0, 0.0, 1.0],  # Blue
                [1.0, 0.5, 0.0],  # Orange
                [0.5, 0.0, 1.0]   # Purple
            ]
            
            for i in range(n_clusters):
                if visited[i]:
                    continue
                    
                current_label, current_info = clusters[i]
                current_center = current_info['center']
                current_group = [current_label]
                visited[i] = True
                
                for j in range(i + 1, n_clusters):
                    if visited[j]:
                        continue
                        
                    other_label, other_info = clusters[j]
                    other_center = other_info['center']
                    
                    horizontal_dist = np.sqrt((current_center[0] - other_center[0])**2 + 
                                            (current_center[1] - other_center[1])**2)
                    vertical_dist = abs(current_center[2] - other_center[2])
                    
                    if (horizontal_dist < horizontal_tolerance and 
                        vertical_dist > vertical_tolerance):
                        current_group.append(other_label)
                        visited[j] = True
                
                if len(current_group) > 0:
                    group_color = group_colors[group_id % len(group_colors)]
                    stacked_groups[f"group_{group_id}"] = {
                        'instance_labels': current_group,
                        'instance_count': len(current_group),
                        'instances': {label: cluster_info[label] for label in current_group},
                        'color': group_color
                    }
                    
                    # Add group visualization - create a line set connecting stacked instances
                    if len(current_group) > 1:  # Only create connections for groups with multiple instances
                        group_centers = [cluster_info[label]['center'] for label in current_group]
                        # Sort by z-coordinate to connect vertically
                        group_centers.sort(key=lambda x: x[2])
                        
                        lines = [[i, i+1] for i in range(len(group_centers)-1)]
                        line_set = o3d.geometry.LineSet()
                        line_set.points = o3d.utility.Vector3dVector(group_centers)
                        line_set.lines = o3d.utility.Vector2iVector(lines)
                        line_set.colors = o3d.utility.Vector3dVector([group_color for _ in lines])
                        geometries.append(line_set)
                    
                    group_id += 1
        
        if stacked_groups == None:
            stacked_groups = None
        # Color points based on original prediction or group membership
        group_label_map = {}
        for group_name, group_info in stacked_groups.items():
            for label in group_info['instance_labels']:
                group_label_map[label] = group_info['color']
        
        for i, label in enumerate(labels):
            if label == -1:
                colors[i] = color_map[-1]
            elif label in group_label_map:
                colors[i] = group_label_map[label]
            else:
                colors[i] = color_map[cropped_pred[i]]
        
        pcd.colors = o3d.utility.Vector3dVector(colors)
        geometries.append(pcd)
        
        # Visualize everything
        o3d.visualization.draw_geometries(geometries)
        
        if stacked_groups:
            print("\nStacked Instance Groups:")
            for group_name, group_info in stacked_groups.items():
                print(f"\n{group_name} (Instances: {group_info['instance_count']}):")
                for label in group_info['instance_labels']:
                    instance = cluster_info[label]
                    print(f"  Cluster {label} ({instance['type']}):")
                    print(f"    Center: {instance['center']}")
                    print(f"    Extent: {instance['extent']}")
        else:
            print("No guardrails found.")

        return n_clusters, gp_instance_count, gb_instance_count, cluster_info, stacked_groups

    except Exception as e:
        print(f"Error: {str(e)}")
        return None, None, None, None, None
    
def check_classes_below_groups_in_bbox(pred_path, stacked_groups, floor_class=2):
    """
    Check for points of classes other than floor (class 2) directly below the bounding box region of stacked groups.
    
    Parameters:
    - points: Nx3 numpy array of point coordinates
    - pred: Nx1 numpy array of class predictions
    - stacked_groups: Dictionary containing grouped instance information from analyze_point_cloud_instances_with_oriented_bboxes
    - floor_class: Integer representing the floor class (default: 2)
    
    Returns:
    - dict: Dictionary with group names as keys and lists of detected classes below their bounding box region
    """
    if not stacked_groups:
        print("No stacked groups provided")
        return {}
    
    # Create dictionary to store results
    classes_below = {}

    points, pred = read_data(pred_path)
    
    # For each group
    for group_name, group_info in stacked_groups.items():
        # Get all instances in the group
        instances = group_info['instances']
        
        # Find the group's bounding box extents (min/max x, y, and lowest z)
        min_x = float('inf')
        max_x = float('-inf')
        min_y = float('inf')
        max_y = float('-inf')
        min_z = float('inf')
        
        for label, instance_info in instances.items():
            center = instance_info['center']
            extent = instance_info['extent']
            # Calculate bounding box limits for this instance
            half_extent_x = extent[0] / 2
            half_extent_y = extent[1] / 2
            half_extent_z = extent[2] / 2
            
            min_x = min(min_x, center[0] - half_extent_x)
            max_x = max(max_x, center[0] + half_extent_x)
            min_y = min(min_y, center[1] - half_extent_y)
            max_y = max(max_y, center[1] + half_extent_y)
            min_z = min(min_z, center[2] - half_extent_z)
        
        # Create mask for points directly below the group's bounding box
        below_mask = (
            (points[:, 2] < min_z) &  # Below the lowest z
            (points[:, 0] >= min_x) & (points[:, 0] <= max_x) &  # Within x bounds
            (points[:, 1] >= min_y) & (points[:, 1] <= max_y)    # Within y bounds
        )
        
        # Get predictions for points below within the bounding box region
        below_preds = pred[below_mask]
        
        # Get unique classes below, excluding GB (3), GP (4), and floor (2)
        unique_classes = np.unique(below_preds)
        detected_classes = [cls for cls in unique_classes 
                          if cls not in [2, 3, 4]]
        
        # Store results if any non-floor, non-GB/GP classes are found
        if detected_classes:
            classes_below[group_name] = {
                'detected_classes': detected_classes,
                'point_counts': {cls: np.sum(below_preds == cls) for cls in detected_classes},
                'bbox_bounds': {'min_x': min_x, 'max_x': max_x, 'min_y': min_y, 'max_y': max_y, 'min_z': min_z}
            }
    
    # Print results
    if classes_below:
        print("\nClasses detected directly below stacked group bounding boxes (excluding floor class 2, GB 3, GP 4):")
        for group_name, info in classes_below.items():
            bounds = info['bbox_bounds']
            print(f"\n{group_name} (Min Z: {bounds['min_z']:.3f}, X: [{bounds['min_x']:.3f}, {bounds['max_x']:.3f}], Y: [{bounds['min_y']:.3f}, {bounds['max_y']:.3f}]):")
            for cls in info['detected_classes']:
                count = info['point_counts'][cls]
                print(f"  Class {cls}: {count} points")
    else:
        print("\nNo classes other than floor (2), GB (3), or GP (4) detected directly below stacked group bounding boxes")
    
    return classes_below


def classify_group_safety(stacked_groups, classes_below, slant_threshold_degrees=10.0):
    """
    Classify stacked groups as safe or unsafe based on instance count, points below, and guardrail horizontal alignment.
    
    Conditions:
    - Safe: 3 instances OR 2 instances with points (other than class 2, 3, 4) below, AND all guardrails are horizontal (within 10°)
    - Unsafe: Any group with a guardrail slanting > 10° from horizontal OR all other cases
    
    Parameters:
    - stacked_groups: Dictionary containing grouped instance information from analyze_point_cloud_instances_with_oriented_bboxes
    - classes_below: Dictionary from check_classes_below_groups_in_bbox with classes detected below groups
    - slant_threshold_degrees: Maximum allowed slant angle in degrees from horizontal (default: 10.0°)
    
    Returns:
    - dict: Dictionary with group names as keys and their safety classification
    """
    if not stacked_groups:
        print("No stacked groups to classify")
        return {}
    
    # Convert slant threshold from degrees to cosine similarity
    slant_threshold = np.cos(np.deg2rad(slant_threshold_degrees))  # Cosine of 10° ≈ 0.9848
    
    safety_classification = {}
    
    for group_name, group_info in stacked_groups.items():
        instance_count = group_info['instance_count']
        has_points_below = group_name in classes_below
        instances = group_info['instances']
        
        # Check for slanting guardrails (not horizontal)
        is_slanting = False
        for label, instance_info in instances.items():
            # Get the rotation matrix from the oriented bounding box
            R = instance_info['rotation']
            # The first column of R typically represents the longest horizontal axis (x-axis of the OBB)
            x_axis = R[:, 0]  # Assuming x-axis is the primary horizontal direction of the guardrail board
            
            # Project the x-axis onto the horizontal plane (x-y plane) by setting z-component to 0
            horizontal_vector = np.array([x_axis[0], x_axis[1], 0])
            if np.linalg.norm(horizontal_vector) == 0:  # Rare case where x-axis is vertical
                horizontal_vector = np.array([1, 0, 0])  # Default to global x-axis
            
            # Normalize vectors
            x_axis_norm = x_axis / np.linalg.norm(x_axis)
            horizontal_vector_norm = horizontal_vector / np.linalg.norm(horizontal_vector)
            
            # Cosine similarity between the guardrail's x-axis and the horizontal plane
            cosine_similarity = np.dot(x_axis_norm, horizontal_vector_norm)
            
            # If cosine similarity is less than the threshold, the guardrail is slanting > 10° from horizontal
            if abs(cosine_similarity) < slant_threshold:  # e.g., < cos(10°) ≈ 0.9848
                is_slanting = True
                break
        
        if is_slanting:
            classification = "unsafe"
            reason = f"Guardrail board slants more than {slant_threshold_degrees}° from horizontal"
        elif instance_count == 3:
            classification = "safe"
            reason = "Exactly 3 instances"
        elif instance_count == 2 and has_points_below:
            classification = "safe"
            reason = f"Exactly 2 instances with points below: {classes_below[group_name]['detected_classes']}"
        else:
            classification = "unsafe"
            if instance_count == 2:
                reason = "Exactly 2 instances but no points below (excluding floor, GB, GP)"
            elif instance_count == 1:
                reason = "Only 1 instance"
            else:
                reason = f"Instance count ({instance_count}) not equal to 2 or 3"
        
        safety_classification[group_name] = {
            'classification': classification,
            'reason': reason,
            'instance_count': instance_count
        }
    
    print("\nSafety Classification of Stacked Groups:")
    for group_name, info in safety_classification.items():
        print(f"\n{group_name} ({info['instance_count']} instances):")
        print(f"  Classification: {info['classification']}")
        print(f"  Reason: {info['reason']}")
    
    return safety_classification


def compare_gb_groups_safebim_vs_data(safebim_ifc_path, data_stacked_groups, safety_classification, distance_threshold=1.0):
    """
    Compare "Safety Guardrail" elements from a SafeBIM IFC file with GB groups from point cloud data.
    Checks if all guardrails in the IFC model are present in the point cloud GB groups using bounding box comparisons,
    and includes safety classification for matched groups.
    
    Parameters:
    - safebim_ifc_path: Path to the SafeBIM IFC file
    - data_stacked_groups: Dictionary of stacked groups from the point cloud dataset
    - safety_classification: Dictionary from classify_group_safety with safety status of point cloud groups
    - distance_threshold: Maximum distance (in same units as point cloud/IFC) to consider 
                         groups as matching (default: 1.0)
    
    Returns:
    - dict: Comparison results showing presence and safety status of IFC guardrails in point cloud GB groups
    """
    # Open IFC file
    try:
        #print(safebim_ifc_path)
        ifc_file = ifcopenshell.open(safebim_ifc_path)
        print(ifc_file)
    except Exception as e:
        #print(f"Error opening IFC file: {str(e)}")
        return {}
    
    # Initialize IFC geometry settings
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    
    comparison_results = {}
    
    # Identify Safety Guardrail elements from SafeBIM IFC
    safebim_guardrails = {}
    guardrail_elements = ifc_file.by_type("IfcRailing")
    
    for element in guardrail_elements:
        predefined_type = element.PredefinedType if hasattr(element, 'PredefinedType') else None
        name = element.Name if hasattr(element, 'Name') else "Unnamed"
        
        if predefined_type == "GUARDRAIL" or "guardrail" in name.lower():
            try:
                shape = ifcopenshell.geom.create_shape(settings, element)
                verts = np.array(shape.geometry.verts).reshape(-1, 3)
                
                min_coords = np.min(verts, axis=0)
                max_coords = np.max(verts, axis=0)
                center = (min_coords + max_coords) / 2
                extent = max_coords - min_coords
                
                safebim_guardrails[element.GlobalId] = {
                    'center': center,
                    'extent': extent,
                    'min_coords': min_coords,
                    'max_coords': max_coords,
                    'name': name
                }
                
                print(f"\nSafety Guardrail Found - GlobalId: {element.GlobalId}")
                print(f"  Name: {name}")
                print(f"  Center: {center}")
                print(f"  Extent: {extent}")
                print(f"  Min Coords: {min_coords}")
                print(f"  Max Coords: {max_coords}")
                
            except Exception as e:
                print(f"Error processing IFC element {element.GlobalId}: {str(e)}")
                continue
    
    if not safebim_guardrails:
        print("No Safety Guardrail elements found in SafeBIM IFC file")
        return {}
    
    # Identify GB groups from point cloud dataset
    data_gb_groups = {}
    if data_stacked_groups:
        for group_name, group_info in data_stacked_groups.items():
            gb_instances = {label: info for label, info in group_info['instances'].items() 
                           if info['type'] == 'GB'}
            if gb_instances:
                centers = [info['center'] for info in group_info['instances'].values()]
                group_center = np.mean(centers, axis=0)
                min_coords = np.array([np.min([info['center'] - info['extent']/2 for info in gb_instances.values()], axis=0)])
                max_coords = np.array([np.max([info['center'] + info['extent']/2 for info in gb_instances.values()], axis=0)])
                data_gb_groups[group_name] = {
                    'center': group_center,
                    'instance_count': group_info['instance_count'],
                    'gb_count': len(gb_instances),
                    'min_coords': min_coords.flatten(),
                    'max_coords': max_coords.flatten()
                }
                
                print(f"\nPoint Cloud GB Group Found - Group Name: {group_name}")
                print(f"  Center: {group_center}")
                print(f"  Instance Count: {group_info['instance_count']}")
                print(f"  GB Count: {len(gb_instances)}")
                print(f"  Min Coords: {min_coords.flatten()}")
                print(f"  Max Coords: {max_coords.flatten()}")
    else:
        print("No stacked groups provided from point cloud data")
    
    # Compare IFC guardrails with point cloud GB groups
    for guardrail_id, guardrail_info in safebim_guardrails.items():
        guardrail_center = guardrail_info['center']
        guardrail_min = guardrail_info['min_coords']
        guardrail_max = guardrail_info['max_coords']
        match_found = False
        matching_group_name = None
        min_distance = float('inf')
        safety_info = {'classification': 'unsafe', 'reason': 'Not present in point cloud'}
        
        if data_gb_groups:  # Only check if there are GB groups
            for group_name, data_info in data_gb_groups.items():
                data_center = data_info['center']
                data_min = data_info['min_coords']
                data_max = data_info['max_coords']
                
                distance = np.linalg.norm(guardrail_center - data_center)
                
                overlap = (
                    guardrail_min[0] <= data_max[0] + distance_threshold and
                    guardrail_max[0] >= data_min[0] - distance_threshold and
                    guardrail_min[1] <= data_max[1] + distance_threshold and
                    guardrail_max[1] >= data_min[1] - distance_threshold and
                    guardrail_min[2] <= data_max[2] + distance_threshold and
                    guardrail_max[2] >= data_min[2] - distance_threshold
                )
                
                if distance <= distance_threshold or overlap:
                    match_found = True
                    if distance < min_distance:
                        min_distance = distance
                        matching_group_name = group_name
                        # Use safety classification if available for matched group
                        safety_info = safety_classification.get(group_name, 
                                                                {'classification': 'unknown', 
                                                                 'reason': 'No safety data'})
        
        comparison_results[guardrail_id] = {
            'present_in_point_cloud': match_found,
            'matching_group_name': matching_group_name if match_found else None,
            'distance': min_distance if match_found else None,
            'guardrail_name': guardrail_info['name'],
            'safety_classification': safety_info['classification'],
            'safety_reason': safety_info['reason']
        }
    
    # Print comparison results
    print("\nComparison of SafeBIM Safety Guardrails with Point Cloud GB Groups:")
    if not comparison_results:
        print("No guardrails to compare")
    else:
        for guardrail_id, result in comparison_results.items():
            print(f"\nIFC Guardrail GlobalId: {guardrail_id}")
            print(f"  Name: {result['guardrail_name']}")
            if result['present_in_point_cloud']:
                print(f"  Present in Point Cloud: Yes")
                print(f"  Matching Point Cloud Group: {result['matching_group_name']}")
                print(f"  Distance: {result['distance']:.3f} units")
                print(f"  Safety Classification: {result['safety_classification']}")
                print(f"  Safety Reason: {result['safety_reason']}")
            else:
                print(f"  Present in Point Cloud: No (no match within {distance_threshold} units or bounding box overlap)")
                print(f"  Safety Classification: {result['safety_classification']}")
                print(f"  Safety Reason: {result['safety_reason']}")
    
    return comparison_results

# # Example usage for testing
# if __name__ == "__main__":
#     safebim_ifc_path = "/home/cme-ex-teizerj1/Phd/Projects/Beeyonders/Journal/FIRA_SafeBIM_usecase.ifc"
#     data_stacked_groups = {
#         "group_0": {
#             "instance_count": 2,
#             "instances": {
#                 0: {"type": "GB", "center": np.array([1.0, 1.0, 1.0]), "extent": np.array([0.5, 0.5, 0.5])},
#                 1: {"type": "GB", "center": np.array([1.0, 1.0, 1.5]), "extent": np.array([0.5, 0.5, 0.5])}
#             }
#         }
#     }
#     safety_classification = {
#         "group_0": {"classification": "unsafe", "reason": "Exactly 2 instances but no points below"}
#     }
    
#     comparison_results = compare_gb_groups_safebim_vs_data(safebim_ifc_path, data_stacked_groups, safety_classification)


def modify_guardrail_colors(safebim_ifc_path, comparison_results, stacked_groups, output_ifc_path=None, unsafe_color=(1.0, 0.0, 0.0)):
    """
    Modify the color of unsafe guardrail elements in the IFC file and save to a new file.
    If stacked_groups is None, all guardrails are colored as unsafe (red).
    
    Parameters:
    - safebim_ifc_path: Path to the original SafeBIM IFC file
    - comparison_results: Dictionary from compare_gb_groups_safebim_vs_data with guardrail safety status
    - stacked_groups: Dictionary of stacked groups from analyze_point_cloud_instances_with_oriented_bboxes
    - output_ifc_path: Path to save the modified IFC file (defaults to original path with '_modified' suffix)
    - unsafe_color: Tuple (R, G, B) for the color of unsafe guardrails (default: red, (1.0, 0.0, 0.0))
    
    Returns:
    - str: Path to the saved modified IFC file
    """
    try:
        # Open the original IFC file
        ifc_file = ifcopenshell.open(safebim_ifc_path)
        print(f"Opened IFC file for modification: {ifc_file}")
    except Exception as e:
        print(f"Error opening IFC file for modification: {str(e)}")
        return None

    # Get or create the owner history
    owner_history = ifc_file.by_type("IfcOwnerHistory")[0] if ifc_file.by_type("IfcOwnerHistory") else \
                    ifc_file.create_entity("IfcOwnerHistory", 
                                           OwningUser=ifc_file.create_entity("IfcPersonAndOrganization"),
                                           OwningApplication=ifc_file.create_entity("IfcApplication"),
                                           ChangeAction="MODIFIED")

    # Define the color for unsafe guardrails
    unsafe_color_entity = ifc_file.create_entity("IfcColourRgb", 
                                                Name="UnsafeGuardrailColor", 
                                                Red=unsafe_color[0], 
                                                Green=unsafe_color[1], 
                                                Blue=unsafe_color[2])

    # Create a surface style for unsafe guardrails
    unsafe_surface_style = ifc_file.create_entity("IfcSurfaceStyle", 
                                                 Name="UnsafeGuardrailStyle", 
                                                 Side="BOTH", 
                                                 Styles=[ifc_file.create_entity("IfcSurfaceStyleShading", 
                                                                                SurfaceColour=unsafe_color_entity)])

    # If stacked_groups is None, color all guardrails as unsafe
    if stacked_groups is None:
        print("No stacked groups detected - coloring all guardrails as unsafe")
        guardrail_elements = ifc_file.by_type("IfcRailing")
        for guardrail in guardrail_elements:
            predefined_type = guardrail.PredefinedType if hasattr(guardrail, 'PredefinedType') else None
            name = guardrail.Name if hasattr(guardrail, 'Name') else "Unnamed"
            if predefined_type == "GUARDRAIL" or "guardrail" in name.lower():
                product_shape = guardrail.Representation
                if not product_shape:
                    print(f"No representation found for guardrail {guardrail.GlobalId}")
                    continue

                body_representation = None
                for rep in product_shape.Representations:
                    if rep.RepresentationIdentifier == "Body" and rep.RepresentationType == "SweptSolid":
                        body_representation = rep
                        break
                
                if not body_representation:
                    print(f"No Body/SweptSolid representation found for guardrail {guardrail.GlobalId}")
                    continue

                styled_items_updated = False
                for item in body_representation.Items:
                    styled_items = [si for si in ifc_file.by_type("IfcStyledItem") if si.Item == item]
                    if styled_items:
                        for styled_item in styled_items:
                            styled_item.Styles = [unsafe_surface_style]
                            styled_items_updated = True
                            print(f"Updated existing styled item for guardrail {guardrail.GlobalId} ({name})")
                    else:
                        styled_item = ifc_file.create_entity("IfcStyledItem", 
                                                             Item=item, 
                                                             Styles=[unsafe_surface_style], 
                                                             Name=f"UnsafeStyled_{guardrail.GlobalId}")
                        styled_items_updated = True
                        print(f"Created new styled item for guardrail {guardrail.GlobalId} ({name})")

                if not styled_items_updated:
                    print(f"No styled items updated for guardrail {guardrail.GlobalId} - check representation structure")
    else:
        # Iterate through guardrails and update their styled items if unsafe (based on comparison_results)
        for guardrail_id, result in comparison_results.items():
            if result['safety_classification'] == "unsafe":
                guardrail = ifc_file.by_guid(guardrail_id)
                if not guardrail:
                    print(f"Guardrail with GlobalId {guardrail_id} not found in IFC file")
                    continue

                product_shape = guardrail.Representation
                if not product_shape:
                    print(f"No representation found for guardrail {guardrail_id}")
                    continue

                body_representation = None
                for rep in product_shape.Representations:
                    if rep.RepresentationIdentifier == "Body" and rep.RepresentationType == "SweptSolid":
                        body_representation = rep
                        break
                
                if not body_representation:
                    print(f"No Body/SweptSolid representation found for guardrail {guardrail_id}")
                    continue

                styled_items_updated = False
                for item in body_representation.Items:
                    styled_items = [si for si in ifc_file.by_type("IfcStyledItem") if si.Item == item]
                    if styled_items:
                        for styled_item in styled_items:
                            styled_item.Styles = [unsafe_surface_style]
                            styled_items_updated = True
                            print(f"Updated existing styled item for guardrail {guardrail_id} ({result['guardrail_name']})")
                    else:
                        styled_item = ifc_file.create_entity("IfcStyledItem", 
                                                             Item=item, 
                                                             Styles=[unsafe_surface_style], 
                                                             Name=f"UnsafeStyled_{guardrail_id}")
                        styled_items_updated = True
                        print(f"Created new styled item for guardrail {guardrail_id} ({result['guardrail_name']})")

                if not styled_items_updated:
                    print(f"No styled items updated for guardrail {guardrail_id} - check representation structure")

    # Determine output path if not provided
    if output_ifc_path is None:
        base, ext = os.path.splitext(safebim_ifc_path)
        output_ifc_path = f"{base}_modified{ext}"

    # Save the modified IFC file
    try:
        ifc_file.write(output_ifc_path)
        print(f"Modified IFC file saved as: {output_ifc_path}")
    except Exception as e:
        print(f"Error saving modified IFC file: {str(e)}")
        return None

    return output_ifc_path

if __name__ == "__main__":
    # Replace with your file paths
    Safe_BIM_pred = "/home/cme-ex-teizerj1/Phd/Projects/ResPointNet2-Guardrails/log_eval/Guardrails_Journal_v2/Journal_SafeBIM/results/Area_FIRASafeBIM_pred.ply"
    pred_path = "/home/cme-ex-teizerj1/Phd/Projects/ResPointNet2-Guardrails/log_eval/Guardrails_Journal_v2/Journal_transformed_Areas_with_metrics/results/Transformed_Area_11_pred.ply"
    ifc_path = "/home/cme-ex-teizerj1/Phd/Projects/Beeyonders/Journal/FIRA_SafeBIM_usecase.ifc"
    
    # Analyze second dataset
    data_results = analyze_point_cloud_instances_with_oriented_bboxes(pred_path)
    if data_results is not None:
        data_n_clusters, data_gp_count, data_gb_count, data_cluster_info, data_stacked_groups = data_results
        # Proceed with further analysis only if results are valid
        if data_stacked_groups is not None:
            #print(data_stacked_groups)
            data_classes_below = check_classes_below_groups_in_bbox(pred_path, data_stacked_groups)
            data_safety_classification = classify_group_safety(data_stacked_groups, data_classes_below)
            
            if data_safety_classification is not None:
                comparison_results = compare_gb_groups_safebim_vs_data(ifc_path, data_stacked_groups, data_safety_classification, distance_threshold=0.5)
                
                if comparison_results:
                    modified_ifc_path = modify_guardrail_colors(ifc_path, comparison_results, data_stacked_groups)
                    if modified_ifc_path:
                        print(f"Successfully modified and saved IFC file at: {modified_ifc_path}")
                    else:
                        print("Failed to modify IFC file")
        else:
            # Handle case where no stacked groups are found
            print("No stacked groups found - coloring all guardrails as unsafe")
            comparison_results = compare_gb_groups_safebim_vs_data(ifc_path, None, {})  # Empty safety classification
            modified_ifc_path = modify_guardrail_colors(ifc_path, comparison_results, data_stacked_groups)
            if modified_ifc_path:
                print(f"Successfully modified and saved IFC file with all guardrails marked unsafe at: {modified_ifc_path}")
            else:
                print("Failed to modify IFC file")
    else:
        print("No valid analysis results for point cloud - skipping further processing")


    