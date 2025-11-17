#!/usr/bin/env python3
"""
Surface data structure definitions and conversion utilities.

Defines proper data classes for surface representations and factory methods
for converting between different formats.
"""

import numpy as np
import jax.numpy as jnp
from typing import Dict, List, Tuple, Union, Any
from dataclasses import dataclass


@dataclass
class SurfaceElement:
    """Single surface element (face)."""
    element_type: str  # 'quad4', 'tri3', etc.
    node_indices: np.ndarray  # Node connectivity
    element_id: int = 0  # Optional element ID


@dataclass  
class SurfaceData:
    """Complete surface data for a named surface."""
    name: str
    elements: List[SurfaceElement]
    
    @property
    def count(self) -> int:
        return len(self.elements)
    
    @property
    def element_types(self) -> set:
        return {elem.element_type for elem in self.elements}
    
    def to_faces_array(self) -> Tuple[np.ndarray, str]:
        """Convert to (faces_array, dominant_type) format."""
        if len(self.elements) == 0:
            return np.array([]), "unknown"
            
        # Get dominant element type
        type_counts = {}
        for elem in self.elements:
            type_counts[elem.element_type] = type_counts.get(elem.element_type, 0) + 1
        dominant_type = max(type_counts.keys(), key=type_counts.get)
        
        # Stack face arrays
        face_arrays = [elem.node_indices for elem in self.elements]
        faces_array = np.stack(face_arrays, axis=0)  # (n_faces, nodes_per_face)
        
        return faces_array, dominant_type
    
    def to_jax_format(self) -> Dict[str, Any]:
        """Convert to JAX-compatible numerical format."""
        faces_array, dominant_type = self.to_faces_array()
        
        type_map = {'tri3': 1, 'quad4': 2, 'tri6': 3, 'quad8': 4, 'quad9': 5}
        type_id = type_map.get(dominant_type, 0)
        
        return {
            'faces': faces_array,
            'type': dominant_type,
            'type_id': type_id,
            'count': len(self.elements),
            'nodes_per_face': faces_array.shape[1] if faces_array.ndim > 1 else 0,
        }


class SurfaceFactory:
    """Factory for creating SurfaceData from various input formats."""
    
    @staticmethod
    def from_tuple_list(name: str, tuple_list: List[Tuple[str, np.ndarray]]) -> SurfaceData:
        """Create from list of (element_type, node_array) tuples."""
        elements = []
        for i, (elem_type, node_indices) in enumerate(tuple_list):
            elements.append(SurfaceElement(
                element_type=elem_type,
                node_indices=np.asarray(node_indices),
                element_id=i
            ))
        return SurfaceData(name=name, elements=elements)
    
    @staticmethod
    def from_faces_dict(name: str, faces_dict: Dict[str, Any]) -> SurfaceData:
        """Create from dict with 'faces' array and 'type' info."""
        faces_array = faces_dict['faces']
        elem_type = faces_dict.get('type', 'quad4')
        
        elements = []
        for i, face_nodes in enumerate(faces_array):
            elements.append(SurfaceElement(
                element_type=elem_type,
                node_indices=np.asarray(face_nodes),
                element_id=i
            ))
        return SurfaceData(name=name, elements=elements)
    
    @staticmethod
    def from_element_type_dict(name: str, element_dict: Dict[str, Any]) -> SurfaceData:
        """Create from dict with element type keys pointing to face data."""
        # Example: {'quad4': array([[1,2,3,4], ...]), 'tri3': array([[5,6,7], ...])}
        elements = []
        element_id = 0
        
        for elem_type, face_data in element_dict.items():
            # Handle both numpy arrays and JAX arrays
            try:
                # Try numpy conversion first
                faces_array = np.asarray(face_data)
            except Exception:
                # If that fails, it might be a JAX array - keep as is
                faces_array = face_data
            
            # Handle both 1D and 2D face data
            if hasattr(faces_array, 'ndim'):
                ndim = faces_array.ndim
            else:
                # Fallback for array-like objects without ndim
                ndim = len(np.array(faces_array).shape)
            
            if ndim == 1:
                # Single face: [1, 2, 3, 4]
                elements.append(SurfaceElement(
                    element_type=elem_type,
                    node_indices=faces_array,
                    element_id=element_id
                ))
                element_id += 1
            else:
                # Multiple faces: [[1,2,3,4], [5,6,7,8], ...]
                for i, face_nodes in enumerate(faces_array):
                    try:
                        node_indices = np.asarray(face_nodes)
                    except Exception:
                        # Keep as JAX array if conversion fails
                        node_indices = face_nodes
                    
                    elements.append(SurfaceElement(
                        element_type=elem_type,
                        node_indices=node_indices,
                        element_id=element_id
                    ))
                    element_id += 1
                    
        return SurfaceData(name=name, elements=elements)
    
    @staticmethod
    def from_xml_elements(name: str, xml_elements: List[str]) -> SurfaceData:
        """Create from XML-like element strings (future extension)."""
        # Example: '<quad4 id="1">1,2,22,21</quad4>'
        # This would be implemented when we encounter this format
        raise NotImplementedError("XML element parsing not yet implemented")
    
    @staticmethod  
    def detect_and_convert(name: str, data: Any) -> SurfaceData:
        """Auto-detect format and convert to SurfaceData."""
        
        if isinstance(data, list):
            if len(data) == 0:
                return SurfaceData(name=name, elements=[])
            
            first_item = data[0]
            if isinstance(first_item, tuple) and len(first_item) == 2:
                # Format: [('quad4', array([1,2,3,4])), ...]
                return SurfaceFactory.from_tuple_list(name, data)
            else:
                raise ValueError(f"Unknown list format for surface {name}: {type(first_item)}")
        
        elif isinstance(data, dict):
            if 'faces' in data:
                # Format: {'faces': array([[1,2,3,4], ...]), 'type': 'quad4'}
                return SurfaceFactory.from_faces_dict(name, data)
            else:
                # Check if dict contains element type keys
                keys = list(data.keys())
                element_types = {'tri3', 'quad4', 'tri6', 'quad8', 'quad9', 'hex8', 'penta6'}
                if any(key in element_types for key in keys):
                    # Format: {'quad4': array([[1,2,3,4], ...]), 'tri3': array([[5,6,7], ...])}
                    return SurfaceFactory.from_element_type_dict(name, data)
                else:
                    # Unknown dict structure
                    raise ValueError(f"Unknown dict format for surface {name}. Keys: {keys}")
        
        else:
            raise ValueError(f"Unknown surface format for {name}: {type(data)}")


def convert_surfaces_to_standard_format(surfaces_raw: Dict[str, Any]) -> Dict[str, SurfaceData]:
    """Convert raw surface data to standardized SurfaceData objects."""
    surfaces_standard = {}
    
    for surf_name, surf_raw_data in surfaces_raw.items():
        try:
            surface_data = SurfaceFactory.detect_and_convert(surf_name, surf_raw_data)
            surfaces_standard[surf_name] = surface_data
            print(f"✅ Converted surface '{surf_name}': {surface_data.count} {list(surface_data.element_types)} elements")
        except Exception as e:
            print(f"❌ Failed to convert surface '{surf_name}': {e}")
            print(f"   Raw data type: {type(surf_raw_data)}")
            if hasattr(surf_raw_data, '__len__'):
                print(f"   Raw data length: {len(surf_raw_data)}")
            if isinstance(surf_raw_data, dict):
                print(f"   Raw data keys: {list(surf_raw_data.keys())}")
            continue
    
    return surfaces_standard


def convert_to_jax_format(surfaces_standard: Dict[str, SurfaceData]) -> Dict[str, Dict[str, Any]]:
    """Convert standard SurfaceData to JAX-compatible format."""
    surfaces_jax = {}
    
    for surf_name, surface_data in surfaces_standard.items():
        try:
            surfaces_jax[surf_name] = surface_data.to_jax_format()
            print(f"✅ JAX format for '{surf_name}': {surfaces_jax[surf_name]['faces'].shape}")
        except Exception as e:
            print(f"❌ Failed JAX conversion for '{surf_name}': {e}")
            continue
    
    return surfaces_jax


# Convenience function for the complete pipeline
def process_surfaces_for_jax(surfaces_raw: Dict[str, Any]) -> Tuple[Dict[str, SurfaceData], Dict[str, Dict[str, Any]]]:
    """Complete pipeline: raw -> standard -> JAX format."""
    surfaces_standard = convert_surfaces_to_standard_format(surfaces_raw)
    surfaces_jax = convert_to_jax_format(surfaces_standard)
    return surfaces_standard, surfaces_jax


if __name__ == "__main__":
    # Test the surface processing pipeline
    print("🔬 Testing Surface Data Processing Pipeline")
    print("=" * 60)
    
    # Test with mock data formats
    mock_surfaces = {
        'PressureLoad1': [
            ('quad4', np.array([0, 1, 21, 20])),
            ('quad4', np.array([1, 2, 22, 21])),
        ],
        'SomeOtherSurface': {
            'faces': np.array([[10, 11, 31, 30], [11, 12, 32, 31]]),
            'type': 'quad4'
        }
    }
    
    surfaces_standard, surfaces_jax = process_surfaces_for_jax(mock_surfaces)
    
    print(f"\n📊 Results:")
    print(f"  Standard format: {list(surfaces_standard.keys())}")
    print(f"  JAX format: {list(surfaces_jax.keys())}")
    
    for name, data in surfaces_jax.items():
        print(f"  {name}: {data['faces'].shape} {data['type']} faces")