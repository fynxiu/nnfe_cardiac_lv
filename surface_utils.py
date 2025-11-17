#!/usr/bin/env python3
"""
Surface data utilities for JAX compatibility.

Converts surfaces from mixed string/array format to pure numerical format.
"""

import numpy as np
import jax.numpy as jnp
from typing import Dict, List, Tuple, Any


def convert_surfaces_to_jax_format(surfaces_original: Dict[str, List[Tuple[str, np.ndarray]]]) -> Dict[str, Dict[str, Any]]:
    """
    Convert surfaces from original format to JAX-compatible format.
    
    Original format: {'PressureLoad1': [('quad4', array([n1, n2, n3, n4])), ...]}
    New format: {'PressureLoad1': {'faces': array([[n1, n2, n3, n4], ...]), 'type': 'quad4', 'count': N}}
    
    Args:
        surfaces_original: Original surfaces dict from parse_surfaces_from_mesh
        
    Returns:
        surfaces_jax: JAX-compatible surfaces dict
    """
    surfaces_jax = {}
    
    for surf_name, face_data in surfaces_original.items():
        # Handle different surface formats
        if isinstance(face_data, list):
            # Format 1: [('quad4', array([...]))] - list of tuples
            face_list = face_data
        elif isinstance(face_data, dict):
            # Format 2: {'faces': array([[...]]), 'type': 'quad4'} - already converted?
            if 'faces' in face_data:
                faces_array = face_data['faces']
                elem_type = face_data.get('type', 'quad4')
                surfaces_jax[surf_name] = {
                    'faces': faces_array,
                    'type': elem_type,
                    'type_id': _get_element_type_id(elem_type),
                    'count': faces_array.shape[0] if hasattr(faces_array, 'shape') else 0,
                    'nodes_per_face': faces_array.shape[1] if hasattr(faces_array, 'shape') and len(faces_array.shape) > 1 else 1,
                }
                print(f"Converted surface {surf_name}: dict format -> {faces_array.shape}")
                continue
            else:
                print(f"Warning: Skipping surface {surf_name} - dict without 'faces' key")
                continue
        else:
            print(f"Warning: Skipping surface {surf_name} - unknown format: {type(face_data)}")
            continue
            
        if len(face_list) == 0:
            print(f"Warning: Skipping surface {surf_name} - empty list")
            continue
            
        # Extract element types and face connectivity
        elem_types = []
        face_arrays = []
        
        for elem_type, face_nodes in face_list:
            elem_types.append(elem_type)
            face_arrays.append(np.asarray(face_nodes))
        
        # Check if all elements are the same type (expected for most cases)
        unique_types = set(elem_types)
        if len(unique_types) > 1:
            print(f"Warning: Surface {surf_name} has mixed element types: {unique_types}")
            
        # Stack face arrays into 2D array
        # All face_arrays should have the same shape (e.g., 4 nodes for quad4)
        try:
            faces_array = np.stack(face_arrays, axis=0)  # Shape: (n_faces, nodes_per_face)
        except ValueError as e:
            print(f"Error stacking faces for surface {surf_name}: {e}")
            continue
            
        # Create JAX-compatible surface data
        surfaces_jax[surf_name] = {
            'faces': faces_array,  # (n_faces, nodes_per_face) - pure numerical data
            'type': elem_types[0],  # Dominant element type as string (for reference only)
            'type_id': _get_element_type_id(elem_types[0]),  # Numerical encoding
            'count': len(face_list),
            'nodes_per_face': faces_array.shape[1] if len(faces_array.shape) > 1 else 1,
        }
        
        print(f"Converted surface {surf_name}: {len(face_list)} {elem_types[0]} faces -> {faces_array.shape}")
    
    return surfaces_jax


def _get_element_type_id(elem_type: str) -> int:
    """Convert element type string to numerical ID."""
    type_map = {
        'tri3': 1,   # 3-node triangle
        'quad4': 2,  # 4-node quadrilateral
        'tri6': 3,   # 6-node triangle
        'quad8': 4,  # 8-node quadrilateral
        'quad9': 5,  # 9-node quadrilateral
    }
    return type_map.get(elem_type, 0)  # 0 for unknown types


def convert_surfaces_to_jax_arrays(surfaces_jax: Dict[str, Dict[str, Any]]) -> Dict[str, jnp.ndarray]:
    """
    Convert JAX-compatible surfaces to pure JAX arrays for computation.
    
    Args:
        surfaces_jax: Output from convert_surfaces_to_jax_format
        
    Returns:
        surfaces_arrays: Dict with JAX arrays only
    """
    surfaces_arrays = {}
    
    for surf_name, surf_data in surfaces_jax.items():
        # Only keep the numerical array data
        surfaces_arrays[surf_name] = jnp.array(surf_data['faces'])
        
    return surfaces_arrays


def test_surface_conversion():
    """Test the surface conversion functions."""
    print("🧪 Testing Surface Conversion")
    print("=" * 50)
    
    # Load original surface data
    import sys
    sys.path.append('.')
    from nnfe_parsers import parse_surfaces_from_mesh, parse_feb_mesh
    
    try:
        mesh_file = "data/1x16x10/p2_1x16x10.feb"
        node_ids, X_ref, elems_by_type, elem_ids_by_type = parse_feb_mesh(mesh_file)
        surfaces_original = parse_surfaces_from_mesh(mesh_file, node_ids)
        
        print(f"📥 Original surfaces: {list(surfaces_original.keys())}")
        
        # Convert to JAX format
        surfaces_jax = convert_surfaces_to_jax_format(surfaces_original)
        
        print(f"📤 Converted surfaces:")
        for name, data in surfaces_jax.items():
            print(f"  {name}: faces {data['faces'].shape}, type={data['type']} (id={data['type_id']})")
            
        # Convert to pure JAX arrays
        surfaces_arrays = convert_surfaces_to_jax_arrays(surfaces_jax)
        
        print(f"🔢 JAX arrays:")
        for name, array in surfaces_arrays.items():
            print(f"  {name}: {array.shape} {array.dtype}")
            print(f"    Sample faces: {array[:3]}")
            
        return surfaces_jax, surfaces_arrays
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        print(f"Traceback: {traceback.format_exc()}")
        return None, None


if __name__ == "__main__":
    test_surface_conversion()