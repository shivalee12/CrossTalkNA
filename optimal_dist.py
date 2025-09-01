import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Tuple, Union
import math
import json

class NeutralAtomOptimalDistance:
    def __init__(self, system_params: Union[Dict, str]):
        """
        Initialize with system parameters from your hardware specs
        
        Args:
            system_params: Either a dictionary of parameters or path to JSON file
        """
        if isinstance(system_params, str):
            # Load from JSON file
            self.params = self.load_params_from_json(system_params)
        else:
            # Use dictionary directly
            self.params = system_params
        
        # Physical constants
        self.hbar = 1.054571817e-34  # J⋅s
        self.k_B = 1.380649e-23      # J/K
        self.c = 299792458           # m/s
        
        # Convert C6 from J⋅m⁶ to more convenient units (Hz⋅μm⁶)
        self.C6_SI = self.get_param('rydberg.c6Coefficient')  # J⋅m⁶
        self.C6_convenient = self.C6_SI / self.hbar * 1e36   # Hz⋅μm⁶
    
    def load_params_from_json(self, json_path: str) -> Dict:
        """
        Load parameters from JSON file
        Handles both nested dictionaries and flat key-value pairs
        """
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # If it's a flat dictionary with dot notation keys, return as-is
        if any('.' in key for key in data.keys()):
            return data
        
        # If it's nested, flatten it
        return self.flatten_dict(data)
    
    def flatten_dict(self, nested_dict: Dict, parent_key: str = '', sep: str = '.') -> Dict:
        """
        Flatten nested dictionary with dot notation
        """
        items = []
        for k, v in nested_dict.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self.flatten_dict(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    def get_param(self, key: str, default=None):
        """
        Get parameter value with fallback for missing keys
        Supports both dot notation and nested dictionary access
        """
        # If it's already flattened with dot notation
        if key in self.params:
            return self.params[key]
        
        # Navigate nested dictionary
        keys = key.split('.')
        value = self.params
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
        
    def rydberg_crosstalk_error(self, r_um: float, Omega_Hz: float) -> float:
        """
        Calculate Rydberg interaction crosstalk error
        r_um: distance in micrometers
        Omega_Hz: Rabi frequency in Hz
        """
        if r_um == 0:
            return 1.0
        
        interaction_strength = self.C6_convenient / (r_um**6)  # Hz
        chi = interaction_strength / Omega_Hz
        
        # Crosstalk error probability
        error = chi**2 / (1 + chi**2)
        return min(error, 1.0)
    
    def laser_addressing_error(self, r_um: float, beam_waist_um: float = 1.0) -> float:
        """
        Calculate laser addressing error due to finite beam size
        Assumes Gaussian beam profile
        """
        if r_um == 0:
            return 0.0
            
        intensity_ratio = np.exp(-2 * (r_um / beam_waist_um)**2)
        return intensity_ratio
    
    def movement_induced_error(self, r_um: float, temperature_K: float = 1e-6, 
                             mass_kg: float = 1.45e-25, gate_time_s: float = 1e-6) -> float:
        """
        Calculate movement-induced error during gate operations
        Default: Rb-87 atom mass, 1 μK temperature, 1 μs gate time
        """
        if r_um == 0:
            return 1.0
            
        # Thermal velocity spread
        sigma_thermal_m_per_s = np.sqrt(self.k_B * temperature_K / mass_kg)
        sigma_displacement_m = sigma_thermal_m_per_s * np.sqrt(gate_time_s)
        sigma_displacement_um = sigma_displacement_m * 1e6
        
        # Fractional position uncertainty
        error = (sigma_displacement_um / r_um)**2
        return min(error, 1.0)
    
    def always_on_coupling_error(self, residual_coupling_ratio: float = 0.01, 
                                detuning_MHz: float = 10, gate_time_s: float = 1e-6) -> float:
        """
        Calculate always-on coupling crosstalk
        """
        max_rabi = self.get_param('rydberg.rydbergGlobal.rabiFrequencyRange', 15.8e6)
        if isinstance(max_rabi, list):
            max_rabi = max_rabi[1] if len(max_rabi) > 1 else max_rabi[0]
        
        Omega_residual = residual_coupling_ratio * max_rabi
        Delta_Hz = detuning_MHz * 1e6
        
        if Delta_Hz == 0:
            return 1.0
            
        error = (Omega_residual / Delta_Hz)**2 * np.sin(Delta_Hz * gate_time_s / 2)**2
        return min(error, 1.0)
    
    def measurement_crosstalk_error(self, r_um: float, collection_diameter_um: float = 2.0,
                                  numerical_aperture: float = 0.5, wavelength_um: float = 0.78) -> float:
        """
        Calculate measurement crosstalk due to fluorescence collection
        """
        if r_um == 0:
            return 1.0
            
        solid_angle_factor = (numerical_aperture / 4 / np.pi) * (collection_diameter_um / r_um)**2
        decay_factor = np.exp(-r_um / wavelength_um)
        
        error = solid_angle_factor * decay_factor
        return min(error, 1.0)
    
    def technical_noise_error(self) -> float:
        """
        Calculate technical noise contribution (distance-independent)
        """
        # Rabi frequency error
        rabi_error_rel = self.get_param('performance.rydberg.rydbergGlobal.rabiFrequencyErrorRel', 0.03)
        rabi_error = rabi_error_rel**2
        
        # Detuning error
        detuning_error_Hz = self.get_param('performance.rydberg.rydbergGlobal.detuningError', 1e6)
        detuning_range = self.get_param('rydberg.rydbergGlobal.detuningRange', 125e6)
        if isinstance(detuning_range, list):
            max_detuning_Hz = max(abs(detuning_range[0]), abs(detuning_range[1]))
        else:
            max_detuning_Hz = abs(detuning_range)
        
        detuning_error = (detuning_error_Hz / max_detuning_Hz)**2
        
        return rabi_error + detuning_error
    
    def rydberg_decay_error(self, gate_time_s: float = 1e-6) -> float:
        """
        Calculate Rydberg state decay error
        """
        T1 = self.get_param('performance.rydberg.rydbergGlobal.T1Single', 75e-6)
        gamma = 1 / T1
        
        decay_prob = 1 - np.exp(-gamma * gate_time_s)
        return decay_prob
    
    def total_crosstalk_error(self, r_um: float, Omega_Hz: float, 
                            gate_time_s: float = 1e-6, **kwargs) -> Dict[str, float]:
        """
        Calculate total crosstalk error and breakdown by source
        """
        errors = {}
        
        errors['rydberg'] = self.rydberg_crosstalk_error(r_um, Omega_Hz)
        errors['addressing'] = self.laser_addressing_error(r_um, kwargs.get('beam_waist_um', 1.0))
        errors['movement'] = self.movement_induced_error(r_um, kwargs.get('temperature_K', 1e-6), 
                                                       kwargs.get('mass_kg', 1.45e-25), gate_time_s)
        errors['always_on'] = self.always_on_coupling_error(kwargs.get('residual_coupling_ratio', 0.01),
                                                          kwargs.get('detuning_MHz', 10), gate_time_s)
        errors['measurement'] = self.measurement_crosstalk_error(r_um, kwargs.get('collection_diameter_um', 2.0))
        errors['technical'] = self.technical_noise_error()
        errors['decay'] = self.rydberg_decay_error(gate_time_s)
        
        # Total error (assuming independent errors)
        errors['total'] = sum(errors.values()) - errors['total'] if 'total' in errors else sum(errors.values())
        
        return errors
    
    def find_optimal_distance(self, target_error: float = 1e-3, Omega_Hz: float = None, 
                            gate_time_s: float = 1e-6, **kwargs) -> Tuple[float, Dict]:
        """
        Find optimal distance where total crosstalk error falls below target
        """
        if Omega_Hz is None:
            max_rabi = self.get_param('rydberg.rydbergGlobal.rabiFrequencyRange', 15.8e6)
            if isinstance(max_rabi, list):
                max_rabi = max_rabi[1] if len(max_rabi) > 1 else max_rabi[0]
            Omega_Hz = max_rabi * 0.1  # 10% of max
        
        # Search range in micrometers
        r_range = np.logspace(-1, 2, 1000)  # 0.1 to 100 μm
        
        best_r = None
        min_error = float('inf')
        best_breakdown = None
        
        for r in r_range:
            error_breakdown = self.total_crosstalk_error(r, Omega_Hz, gate_time_s, **kwargs)
            total_error = error_breakdown['total']
            
            if total_error < target_error and total_error < min_error:
                min_error = total_error
                best_r = r
                best_breakdown = error_breakdown
                
        # Also calculate theoretical minimum from Rydberg blockade
        r_blockade = (self.C6_convenient / Omega_Hz)**(1/6)
        
        # Consider hardware constraints
        r_min_hardware = self.get_param('lattice.geometry.spacingRadialMin', 4e-6) * 1e6  # Convert to μm
        
        optimal_r = max(best_r if best_r else r_blockade, r_min_hardware, r_blockade)
        
        result = {
            'optimal_distance_um': optimal_r,
            'optimal_distance_sites': optimal_r / r_min_hardware,
            'blockade_radius_um': r_blockade,
            'hardware_min_um': r_min_hardware,
            'achieved_error': min_error if best_r else self.total_crosstalk_error(optimal_r, Omega_Hz, gate_time_s, **kwargs)['total'],
            'error_breakdown': best_breakdown if best_breakdown else self.total_crosstalk_error(optimal_r, Omega_Hz, gate_time_s, **kwargs),
            'target_error': target_error
        }
        
        return optimal_r, result
    
    def plot_error_analysis(self, Omega_Hz: float = None, gate_time_s: float = 1e-6, 
                          target_error: float = 1e-3, **kwargs):
        """
        Plot error vs distance analysis
        """
        if Omega_Hz is None:
            Omega_Hz = self.params['rydberg.rydbergGlobal.rabiFrequencyRange'][1] * 0.1
            
        r_range = np.logspace(0, 2, 200)  # 1 to 100 μm
        
        errors = {
            'rydberg': [],
            'addressing': [],
            'movement': [],
            'measurement': [],
            'total': []
        }
        
        for r in r_range:
            error_dict = self.total_crosstalk_error(r, Omega_Hz, gate_time_s, **kwargs)
            errors['rydberg'].append(error_dict['rydberg'])
            errors['addressing'].append(error_dict['addressing'])
            errors['movement'].append(error_dict['movement'])
            errors['measurement'].append(error_dict['measurement'])
            errors['total'].append(error_dict['total'])
        
        plt.figure(figsize=(12, 8))
        
        plt.loglog(r_range, errors['rydberg'], 'r-', label='Rydberg Interaction', linewidth=2)
        plt.loglog(r_range, errors['addressing'], 'b--', label='Laser Addressing', linewidth=2)
        plt.loglog(r_range, errors['movement'], 'g:', label='Atomic Movement', linewidth=2)
        plt.loglog(r_range, errors['measurement'], 'm-.', label='Measurement Crosstalk', linewidth=2)
        plt.loglog(r_range, errors['total'], 'k-', label='Total Error', linewidth=3)
        
        plt.axhline(y=target_error, color='orange', linestyle='-', alpha=0.7, 
                   label=f'Target Error ({target_error:.0e})')
        
        # Mark optimal distance
        opt_r, result = self.find_optimal_distance(target_error, Omega_Hz, gate_time_s, **kwargs)
        plt.axvline(x=opt_r, color='red', linestyle='--', alpha=0.7, 
                   label=f'Optimal Distance ({opt_r:.1f} μm)')
        
        # Mark hardware minimum
        r_min_hw = self.params['lattice.geometry.spacingRadialMin'] * 1e6
        plt.axvline(x=r_min_hw, color='gray', linestyle=':', alpha=0.7, 
                   label=f'Hardware Min ({r_min_hw:.1f} μm)')
        
        plt.xlabel('Inter-atomic Distance (μm)')
        plt.ylabel('Crosstalk Error Probability')
        plt.title('Crosstalk Error Analysis vs Inter-atomic Distance')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xlim(1, 100)
        plt.ylim(1e-6, 1)
        
        return result

# Helper function to convert your data format to JSON
def convert_paste_to_json(input_file: str, output_file: str = None):
    """
    Convert your paste.txt format to JSON
    
    Args:
        input_file: Path to your paste.txt file
        output_file: Output JSON file path (optional)
    """
    params = {}
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    for line in lines[1:]:  # Skip header
        line = line.strip()
        if not line:
            continue
            
        parts = line.split('\t')
        if len(parts) >= 2:
            key = parts[0]
            value_str = parts[1]
            
            # Convert to appropriate type
            try:
                # Try scientific notation first
                if 'E' in value_str.upper():
                    value = float(value_str)
                # Try regular float
                elif '.' in value_str:
                    value = float(value_str)
                # Try integer
                else:
                    value = int(value_str)
            except ValueError:
                # Keep as string if conversion fails
                value = value_str
            
            # Handle range parameters (multiple values for same key)
            if key in params:
                if not isinstance(params[key], list):
                    params[key] = [params[key]]
                params[key].append(value)
            else:
                params[key] = value
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(params, f, indent=2)
        print(f"Parameters saved to {output_file}")
    
    return params

# Example usage functions
def create_system_params():
    """Create system parameters dictionary from your data (fallback)"""
    return {
        'rydberg.c6Coefficient': 5.42e-24,  # J⋅m⁶
        'lattice.geometry.spacingRadialMin': 4e-6,  # m
        'lattice.geometry.spacingVerticalMin': 4e-6,  # m
        'rydberg.rydbergGlobal.rabiFrequencyRange': [0, 15.8e6],  # Hz
        'performance.rydberg.rydbergGlobal.rabiFrequencyErrorRel': 0.03,
        'performance.rydberg.rydbergGlobal.detuningError': 1e6,  # Hz
        'rydberg.rydbergGlobal.detuningRange': [-125e6, 125e6],  # Hz
        'performance.rydberg.rydbergGlobal.T1Single': 75e-6,  # s
    }

if __name__ == "__main__":
    # Method 1: Load directly from your JSON file
    calculator = NeutralAtomOptimalDistance("params_aquila.json")
    
 
    print(f"T1 lifetime: {calculator.get_param('performance.rydberg.rydbergGlobal.T1Single', 75e-6)*1e6:.0f} μs\n")
    
    # Calculate optimal distance for different scenarios
    scenarios = [
        {"name": "Conservative (1 MHz Rabi)", "Omega_Hz": 1e6, "target_error": 1e-3, "gate_time_s": 1e-6},
        {"name": "Standard (5 MHz Rabi)", "Omega_Hz": 5e6, "target_error": 1e-3, "gate_time_s": 1e-6},
        {"name": "High-speed (15 MHz Rabi)", "Omega_Hz": 15e6, "target_error": 1e-3, "gate_time_s": 500e-9},
        {"name": "Ultra-low error", "Omega_Hz": 5e6, "target_error": 1e-4, "gate_time_s": 1e-6},
    ]
    
    print("=== Optimal Distance Analysis ===\n")
    
    for scenario in scenarios:
        print(f"--- {scenario['name']} ---")
        opt_dist, result = calculator.find_optimal_distance(**scenario)
        
        print(f"Optimal distance: {result['optimal_distance_um']:.2f} μm")
        print(f"Distance in hardware units: {result['optimal_distance_sites']:.1f}x minimum spacing")
        print(f"Achieved total error: {result['achieved_error']:.2e}")
        print(f"Blockade radius: {result['blockade_radius_um']:.2f} μm")
        
        print("Error breakdown:")
        breakdown = result['error_breakdown']
        for error_type, value in breakdown.items():
            if error_type != 'total':
                percentage = (value / breakdown['total']) * 100 if breakdown['total'] > 0 else 0
                print(f"  {error_type:12s}: {value:.2e} ({percentage:4.1f}%)")
        print()
    
    # Show which factors dominate
    print("=== Quick Usage Guide ===")
    print("1. Save your JSON as 'device_params.json'")
    print("2. Run: calculator = NeutralAtomOptimalDistance('device_params.json')")
    print("3. Find optimal distance:")
    print("   opt_dist, results = calculator.find_optimal_distance(")
    print("       target_error=1e-3,    # 0.1% crosstalk")
    print("       Omega_Hz=5e6,         # 5 MHz Rabi frequency")
    print("       gate_time_s=1e-6      # 1 μs gate time")
    print("   )")
    print("4. Use: results['optimal_distance_um'] for the answer")
    
    # Uncomment to show plot
    # print("\nGenerating error analysis plot...")
    # result_plot = calculator.plot_error_analysis(**scenarios[1])  # Standard scenario
    # plt.show()