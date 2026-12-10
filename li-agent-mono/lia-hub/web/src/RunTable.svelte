<script lang="ts">
  import { labels, time } from './api';
  import type { Run } from './types';
  let { items = [] }: { items?: Run[] } = $props();
</script>

{#if !items.length}
  <div class="empty">还没有记录。</div>
{:else}
  <div class="table-scroll">
    <table>
      <thead><tr>{#each ['运行 / 项目', '创建时间', '结果', '记录完整性'] as title}<th>{title}</th>{/each}</tr></thead>
      <tbody>
        {#each items as item (item.id)}
          <tr>
            <td><a class="run-link" href={'#run/' + item.id}><strong>{item.name || item.id}</strong><small>{item.project || 'default'}</small></a></td>
            <td>{time(item.created_at_ns)}</td>
            <td>{labels[item.execution?.phase || item.state] || item.state}</td>
            <td>{item.storage === 'complete' ? '完整' : '未完成'}</td>
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
{/if}
