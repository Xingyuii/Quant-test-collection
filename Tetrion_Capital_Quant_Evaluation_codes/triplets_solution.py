def triplets(t: int, d: list[int]) -> int:
    d.sort()  # sort ascending
    n = len(d)
    count = 0

    for i in range(n - 2):
        # Use two pointers for second and third elements
        left, right = i + 1, n - 1

        while left < right:
            current_sum = d[i] + d[left] + d[right]
            
            if current_sum <= t:
                # All combinations from left to right are valid
                # This is because d_sorted[left] < d_sorted[left+1] < ... < d_sorted[right]
                count += right - left
                left += 1
            else:
                # Sum is too large, move right pointer left
                right -= 1
    
    return count

"""    
Time Complexity: O(n²)
Space Complexity: O(1) additional space
"""

# Test
if __name__ == "__main__":
    # Test the example from the problem
    t = 8
    d = [1, 2, 3, 4, 5]
    
    result = triplets(t, d)
    print(f"Example: triplets({t}, {d}) = {result}")