#!/usr/bin/env python3
import boto3
import json
import argparse

def test_endpoint_with_client(endpoint_name, runtime):
    """Test the SageMaker endpoint with sample data"""
    
    # Test samples
    test_samples = [
        {
            'zone': 'North',
            'time_of_day': 'Evening',
            'weather': 'Rainy',
            'day_type': 'Weekend',
            'customer_age': 28,
            'previous_orders': 5
        },
        {
            'zone': 'South',
            'time_of_day': 'Morning',
            'weather': 'Sunny',
            'day_type': 'Weekday',
            'customer_age': 35,
            'previous_orders': 10
        },
        {
            'zone': 'East',
            'time_of_day': 'Afternoon',
            'weather': 'Cloudy',
            'day_type': 'Weekend',
            'customer_age': 42,
            'previous_orders': 3
        }
    ]
    
    print("="*60)
    print(f"Testing SageMaker Endpoint: {endpoint_name}")
    print("="*60)
    
    for i, sample in enumerate(test_samples, 1):
        print(f"\nTest Sample {i}:")
        print("-" * 40)
        
        # Display input
        for key, value in sample.items():
            print(f"  {key:15}: {value}")
        
        # Make prediction
        try:
            response = runtime.invoke_endpoint(
                EndpointName=endpoint_name,
                ContentType='application/json',
                Body=json.dumps(sample)
            )
            
            result = json.loads(response['Body'].read().decode())
            
            print(f"\n  🎯 Prediction: {result[0]['prediction']}")
            
            # Show top 3 probabilities
            if 'probabilities' in result[0]:
                probs = result[0]['probabilities']
                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
                print(f"\n  Top 3 Probabilities:")
                for item, prob in sorted_probs:
                    print(f"    • {item:12}: {prob*100:.1f}%")
        
        except Exception as e:
            print(f"\n  ❌ Error: {str(e)}")
    
    print("\n" + "="*60)
    print("Testing complete!")
    print("="*60)

def main():
    parser = argparse.ArgumentParser(description='Test SageMaker endpoint')
    parser.add_argument('--endpoint-name', type=str, required=True, help='Name of the SageMaker endpoint')
    parser.add_argument('--region', type=str, default='us-east-1', help='AWS region')
    parser.add_argument('--profile', type=str, default='edii-ai-bot-1', help='AWS profile')
    
    args = parser.parse_args()
    
    # Set up boto3 session with profile
    import boto3
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    runtime = session.client('sagemaker-runtime')
    
    test_endpoint_with_client(args.endpoint_name, runtime)

if __name__ == '__main__':
    main()