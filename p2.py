import numpy as np
# McCulloch-Pitts Neuron Function
def mc_culloch_pitts_neuron(inputs, weights, threshold):
    # Calculate weighted sum (net input)
    net_input = np.dot(inputs, weights)
    
    # Apply threshold function
    return 1 if net_input >= threshold else 0

def solve_andnot():
    # Weights and threshold for ANDNOT (X1 AND NOT X2)
    weights = np.array([1, -1])   # W1 = 1, W2 = -1
    threshold = 1

    # All possible input combinations
    inputs_list = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])

    # Expected outputs (ANDNOT truth table)
    targets = [0, 0, 1, 0]

    print("\nMcCulloch-Pitts Neuron for ANDNOT Function\n")
    print("X1 X2 | Net Input | Output | Target")
    print("--------------------------------------")

    # Process each input
    for inputs, target in zip(inputs_list, targets):
        net_input = np.dot(inputs, weights)
        output = mc_culloch_pitts_neuron(inputs, weights, threshold)

        print(f"{inputs[0]}  {inputs[1]}  |    {net_input:3}     |   {output}    |   {target}")

# Main execution
if __name__ == "__main__":
    solve_andnot()
