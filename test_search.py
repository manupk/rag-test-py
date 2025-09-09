"""
Test search functionality with different thresholds.
"""

from vector_database import VectorSearcher

def test_search_with_thresholds():
    """Test search with different similarity thresholds."""
    searcher = VectorSearcher()
    
    queries = [
        "The film explores themes of hope, friendship, and redemption through the harsh realities of prison life"#,
        # "Batman superhero movie",
        # "science fiction reality",
        # "mafia crime family",
        # "fantasy adventure"
    ]
    thresholds = [ 0.5]
    
    for query in queries:
        print(f"\n🔍 Testing query: '{query}'")
        print("-" * 50)
        
        for threshold in thresholds:
            print(f"\nThreshold {threshold}:")
            results = searcher.search_by_text(query, limit=3, threshold=threshold)
            
            if results:
                for i, result in enumerate(results, 1):
                    similarity = result.get('similarity', 0)
                    content = result.get('content', '')[:100]
                    print(f"  {i}. Score: {similarity:.3f} - {content}...")
            else:
                print(f"  No results found")

if __name__ == "__main__":
    test_search_with_thresholds()
